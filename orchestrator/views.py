import json

from django.shortcuts import render, redirect, get_object_or_404
from django.urls import reverse
from django.contrib.auth.decorators import login_required
from django.contrib.auth import authenticate, login, logout
from django.contrib import messages
from django.conf import settings
from django.http import HttpResponse, JsonResponse
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_POST
from .models import InferenceInstance, BenchmarkRun, ModelDownload
from .downloader import start_model_download
from .model_lifecycle import delete_installed_model
from .mac_model_fit import check_disk
from .models_folder import folder_problem, free_bytes
from . import app_access, mtp_advice
from .model_utils import model_reads_images, reconcile_stale_downloads, sync_model_download_status, validate_model_folder_name
from .server_manager import (
    parse_launch_mode,
    request_instance_stop,
    delete_instance,
    get_instance_logs,
)
from .answer_defaults import CHAT_MODES, SAMPLING_OPTIONS, values_when_empty
from .app_connections import APPS, PLACES
from .instance_background import restart_instance_in_background, start_instance_in_background
from .instance_locks import USER_ACTION_SLOT_WAIT_SECONDS, InstanceSlotBusy
from .instance_changes import change_lifecycle, change_memory, change_options
from .instance_health import refresh_instance_health
from .model_check import ask_check
from .model_registry import (
    build_registry_defaults_json,
    build_registry_metadata_json,
)
from .native_mtp import needs_model_code
from .reasoning_levels import reasoning_levels
from .perf_profiles import mtp_assistant_suggestions_for_ui_json, perf_profiles_for_ui_json
from .specialized_models import specialized_models
from .server_config_schema import (
    FIELDS_IN_ADVANCED,
    advanced_keys_for_ui_json,
    config_fields_for_ui_json,
    own_fields_for_ui,
    resolve_server_config_from_request,
)
from .gateway_telemetry_services import list_recent_gateway_timings, prompt_cache_hit_rate
from .lifecycle_selectors import LIFECYCLE_UI_CHOICES
from .discover_page import DEFAULT_SORT, discover_context
from .macs import orders, place, rows as macs_rows
from .macs.links import main_link
from .macs.offer import add_offers
from .macs.identity import LinkError
from .model_rows import build_rows, download_progress, kind_choices, list_state, memory_summary, model_modes
from .start_failure import with_advice
from .tool_actions import last_actions
from .translation import HUB_WORDS, TRANSLATION
from .voice_options import added_voices
from .ui_selectors import (
    apply_installed_models_filters,
    fetch_hf_models,
    mlx_models_first,
    parse_mlx_community_param,
    hf_fetch_limit_for_filters,
    list_installed_models,
    parse_installed_models_query,
    SORT_OPTIONS_INSTALLED,
)
from .benchmark_service import (
    BENCHMARK_MAX_REQUESTS_PER_SCENARIO,
    parse_benchmark_form,
    start_benchmark,
    delete_benchmark_run,
)
from .benchmark_results import DEFAULT_PRESET, PRESETS, kind_label, result_page, run_row, speed_by_model
from .benchmark_history import compare_context, history_context
from .conversation_benchmark import PRESETS as CONVERSATION_PRESETS
from .conversation_results import conversation_page
from .benchmark_selectors import (
    benchmark_detail_phase_message,
    benchmark_history_model_query,
    build_benchmark_status_payload,
    build_comparison_snapshot,
)
from .first_model import first_choices
from .process_state import OncePerProcess
from .security_utils import benchmark_compare_export_filename, build_models_redirect_url

_startup_downloads = OncePerProcess()


def ensure_downloads_reconciled() -> None:
    if _startup_downloads.done or folder_problem():
        return
    reconcile_stale_downloads()
    _startup_downloads.done = True


# Authentication Views
_LOGIN_THROTTLE_LIMIT = 8
_LOGIN_THROTTLE_WINDOW_SECONDS = 300


def _login_throttle_key(request, username: str) -> str:
    ip = request.META.get("REMOTE_ADDR") or "unknown"
    return f"nadir-login:{ip}:{username.strip().lower()}"


def login_view(request):
    if request.user.is_authenticated:
        return redirect('servers')

    context = {'started_by_app': app_access.is_enabled()}
    if request.method == 'POST':
        from django.core.cache import cache

        username = request.POST.get('username') or ""
        password = request.POST.get('password')
        throttle_key = _login_throttle_key(request, username)
        attempts = int(cache.get(throttle_key) or 0)
        if attempts >= _LOGIN_THROTTLE_LIMIT:
            messages.error(request, "Too many tries to sign in. Try again later.")
            return render(request, 'orchestrator/login.html', context)

        user = authenticate(request, username=username, password=password)
        if user is not None:
            cache.delete(throttle_key)
            login(request, user)
            return redirect('servers')

        cache.set(
            throttle_key,
            attempts + 1,
            timeout=_LOGIN_THROTTLE_WINDOW_SECONDS,
        )
        messages.error(request, "Wrong user name or password.")

    return render(request, 'orchestrator/login.html', context)


@require_POST
def logout_view(request):
    logout(request)
    return redirect('login')


# Model parsing helper — kept for legacy imports; HF parsing lives in ui_selectors.


@login_required
def search_view(request):
    """Legacy route — redirects to the Models page (Hugging Face tab)."""
    params = {'tab': 'hub'}
    query = request.GET.get('q', '')
    if query:
        params['q'] = query
    return redirect(build_models_redirect_url(params))


@login_required
def models_view(request):
    """The models of this Mac, or the Hugging Face catalog with ``tab=hub``."""
    if request.GET.get('tab') != 'hub':
        return _render_models_page(request)

    ensure_downloads_reconciled()
    sync_model_download_status()
    query, capability, sort, fits_mac = parse_installed_models_query({
        **request.GET.dict(), 'sort': request.GET.get('sort') or DEFAULT_SORT,
    })
    mlx_community = parse_mlx_community_param(request.GET)
    fetch_limit = hf_fetch_limit_for_filters(query, capability, sort, fits_mac=fits_mac)
    found: list[dict] = []
    shown: list[dict] = []
    mac = profile = None
    try:
        mac = place.chosen_mac(request.user, request.GET.get('mac', ''))
        profile = place.profile_of(mac) if mac else None
    except ValueError as exc:
        messages.error(request, str(exc))
    try:
        words = query or (HUB_WORDS if capability == TRANSLATION else "")
        found = fetch_hf_models(words, limit=fetch_limit, mlx_community=mlx_community, profile=profile)
        if mac:
            place.tell_downloads(found, mac)
        check_disk(found, mac.place.get('free_disk') if mac else free_bytes())
        # Hugging Face already applied the text: a second filter would hide what it found.
        shown = mlx_models_first(apply_installed_models_filters(
            found, capability=capability, sort=sort, fits_mac=fits_mac,
        ))
    except Exception as exc:
        messages.error(request, f"Unable to reach the Hugging Face API: {exc}")

    return render(request, 'orchestrator/models.html', {
        'filter_query': query,
        'filter_cap': capability,
        'filter_sort': sort,
        'filter_fits_mac': fits_mac,
        'filter_mlx_community': mlx_community,
        'searched_count': len(found),
        'fetch_limit': fetch_limit,
        'is_browsing': sort == DEFAULT_SORT and not (query or capability),
        'mac': mac,
        'macs': place.macs_to_install_on(request.user),
        **discover_context(shown, mac.name if mac else 'this Mac', profile),
    })


@login_required
def delete_model_view(request):
    if request.method != 'POST':
        return redirect('models')

    folder_name = (request.POST.get('model_name') or '').strip()
    if not folder_name:
        messages.error(request, "Choose a model first.")
        return redirect(f"{reverse('models')}?tab=installed")

    try:
        result = delete_installed_model(folder_name)
        messages.success(
            request,
            (
                f"{result.folder_name} is deleted, with its servers ({result.instances_removed}), "
                f"its tests ({result.benchmark_runs_removed}) and its logs ({result.log_files_removed})."
            ),
        )
    except ValueError as exc:
        messages.error(request, str(exc))
    except Exception as exc:
        messages.error(request, f"The model was not deleted: {exc}")

    return redirect(f"{reverse('models')}?tab=installed")


def _start_download(request, repo_id: str) -> str:
    """On the chosen Mac. Says where."""
    mac = place.chosen_mac(request.user, request.POST.get('mac', ''))
    if mac is None:
        start_model_download(repo_id)
        return ""
    orders.ask_install(mac, repo_id)
    return f" on {mac.name}"


# Download Trigger
@login_required
def download_model_view(request):
    if request.method == 'POST':
        repo_id = request.POST.get('repo_id')
        if repo_id:
            try:
                where = _start_download(request, repo_id)
                messages.success(request, f"{repo_id} is downloading{where}.")
            except (ValueError, LinkError) as exc:
                messages.error(request, str(exc))
        else:
            messages.error(request, "Choose a model first.")
    tab = request.POST.get('tab', 'hub')
    params: dict[str, str] = {'tab': tab}
    for key in ('q', 'cap', 'sort', 'fits_mac', 'mlx_community', 'mac'):
        value = (request.POST.get(key) or '').strip()
        if value:
            params[key] = value
    return redirect(build_models_redirect_url(params))


@login_required
def dashboard_view(request):
    """Legacy route — redirects to the Servers page."""
    return redirect('servers')


def _is_chat(model):
    return any(mode in CHAT_MODES for mode in model_modes(model))


@login_required
def servers_view(request):
    return _render_models_page(request)


def _render_models_page(request):
    ensure_downloads_reconciled()
    sync_model_download_status()
    models = list_installed_models()
    names = [model["name"] for model in models]
    instances = list(InferenceInstance.objects.order_by('-created_at'))
    for instance in instances:
        refresh_instance_health(instance)
    # Read before the rows: a change in between is shown by the next check of the page.
    state = list_state()

    query, capability, sort, _fits_mac = parse_installed_models_query(request.GET)
    # Sorting by Mac fit is for the catalog only.
    sort = 'name_asc' if sort == 'mac_recommended' else sort
    rows = build_rows(models, instances, query=query, capability=capability, sort=sort)
    macs_rows.add_macs(rows, place.macs_to_install_on(request.user), query=query, capability=capability)
    held, partial = macs_rows.take_held(rows, main_link()), macs_rows.partial_rows()
    shown = [*rows['available'], *rows['off'], *held]
    add_offers(shown, request.user)
    elsewhere = macs_rows.page_data(shown)
    is_empty = not models and not instances and not partial and not InferenceInstance.anywhere.exists()
    return render(request, 'orchestrator/servers.html', {
        **rows,
        'list_state': state,
        'rows': shown,
        'held': held,
        'partial': partial,
        'has_rows': bool(shown or partial or rows['unsupported']),
        'is_empty': is_empty,
        'first_choices': first_choices() if is_empty else [],
        'running_count': sum(instance.status == 'RUNNING' for instance in instances),
        'memory': memory_summary(models, instances),
        'filter_query': query,
        'filter_cap': capability,
        'filter_sort': sort,
        'sort_options': SORT_OPTIONS_INSTALLED,
        'kind_choices': kind_choices(),
        'lifecycle_choices': LIFECYCLE_UI_CHOICES,
        'connect_apps': APPS,
        'connect_places': PLACES,
        'downloading_models': ModelDownload.objects.filter(status='DOWNLOADING').order_by('-created_at'),
        'downloads_elsewhere': place.downloads_elsewhere(),
        'page_data': {
            'modes': {model["name"]: model_modes(model) for model in models},
            'kinds': dict(kind_choices()),
            'fields': json.loads(config_fields_for_ui_json()),
            'ownFields': own_fields_for_ui(names, {
                instance.model_name: added_voices(instance.model_name, instance.server_config)
                for instance in instances if instance.launch_mode == 'TTS'
            }),
            'advancedKeys': json.loads(advanced_keys_for_ui_json()),
            'defaults': json.loads(build_registry_defaults_json(names)),
            'registry': json.loads(build_registry_metadata_json(names)),
            'profiles': json.loads(perf_profiles_for_ui_json(names)),
            'mtpAssistants': json.loads(mtp_assistant_suggestions_for_ui_json(names)),
            'alwaysThink': [name for name in names if reasoning_levels(name)],
            'needCode': [name for name in names if needs_model_code(name)],
            'sampling': list(SAMPLING_OPTIONS),
            'inAdvanced': sorted(FIELDS_IN_ADVANCED),
            'whenEmpty': {
                'models': {model["name"]: values_when_empty(model["name"]) for model in models if _is_chat(model)},
                'servers': {
                    str(instance.pk): values_when_empty(instance.model_name, instance.server_config)
                    for instance in instances if instance.launch_mode in CHAT_MODES
                },
            },
            'configs': {str(instance.pk): instance.server_config or {} for instance in instances} | elsewhere['configs'],
            'elsewhere': elsewhere['elsewhere'],
        },
    })


@login_required
def servers_state_view(request):
    """Asked every two seconds by the Models page, to know when to update itself."""
    return JsonResponse({"state": list_state(), **download_progress()})


@login_required
def activity_view(request):
    """What applications asked, how fast the answers came, and the logs of each server."""
    timings = list_recent_gateway_timings(limit=25)
    hit_rate = prompt_cache_hit_rate(timings)
    return render(request, 'orchestrator/activity.html', {
        'recent_gateway_timings': timings,
        'prompt_cache_hit_rate_pct': round(hit_rate * 100) if hit_rate is not None else None,
        'instances': InferenceInstance.objects.order_by('model_name', 'port'),
        'tool_actions': last_actions() if request.user.is_staff else [],
    })


def _launch_mode_ui_label(launch_mode: str, model_name: str) -> str:
    if launch_mode == "MULTIMODAL" and not model_reads_images(model_name):
        return "Text (mlx_vlm)"
    labels = {
        "MULTIMODAL": "Multimodal (mlx_vlm)",
        "EMBEDDING": "Embeddings (mlx-embeddings)",
        "RERANKER": "Rerank (local-reranker)",
        "IMAGE": "Image (mflux)",
        "TTS": "TTS (mlx-audio)",
        "STT": "STT (mlx-audio)",
    }
    return labels.get(launch_mode, "Text (mlx_lm)")


def _parse_optional_instance_port(port_raw: str | None) -> int | None:
    if not port_raw or not str(port_raw).strip():
        return None
    return int(port_raw)


def _flash_start_instance_outcome(request, plan) -> None:
    mode_label = _launch_mode_ui_label(plan.launch_mode, plan.requested_model_name)
    if plan.already_active:
        messages.info(request, f"{mode_label} instance is already active on port {plan.port}.")
        return
    messages.info(
        request,
        f"{mode_label} instance loading on port {plan.port}. "
        "Status turns Running once /health answers and warmup completes.",
    )


# Start Instance Trigger
@login_required
def start_instance_view(request):
    if request.method != 'POST':
        return redirect('servers')

    model_name = (request.POST.get('model_name') or '').strip()
    if not model_name:
        messages.error(request, "Choose a model first.")
        return redirect('servers')

    try:
        port = _parse_optional_instance_port(request.POST.get('port'))
    except ValueError:
        messages.error(request, "The port must be a number.")
        return redirect('servers')

    try:
        launch_mode = parse_launch_mode(request.POST.get('launch_mode', 'TEXT'))
        server_config = resolve_server_config_from_request(
            request.POST,
            launch_mode,
            model_name,
        )
        plan = start_instance_in_background(model_name, port, launch_mode, server_config)
        _flash_start_instance_outcome(request, plan)
    except (ValueError, InstanceSlotBusy) as exc:
        messages.error(request, with_advice(str(exc)))
    except Exception as exc:
        messages.error(request, f"The model did not start: {exc}")

    return redirect('servers')


# Stop Instance Trigger
@login_required
def stop_instance_view(request, instance_id):
    if request.method == 'POST':
        instance = get_object_or_404(InferenceInstance, id=instance_id)
        try:
            if request_instance_stop(instance):
                messages.success(request, f"Instance on port {instance.port} stopped.")
            else:
                messages.info(
                    request,
                    f"Stop queued for port {instance.port}: it will stop as soon as "
                    "the current start/stop operation finishes.",
                )
        except RuntimeError as exc:
            messages.error(request, str(exc))
        except Exception as e:
            messages.error(request, f"Failed to stop instance: {str(e)}")
            
    return redirect('servers')


@login_required
def edit_instance_view(request, instance_id):
    if request.method != 'POST':
        return redirect('servers')

    instance = get_object_or_404(InferenceInstance, id=instance_id)
    port_raw = (request.POST.get('port') or '').strip()
    launch_mode_raw = request.POST.get('launch_mode')
    restart_after = request.POST.get('restart_after') == '1'

    try:
        port = int(port_raw) if port_raw else None
        launch_mode = parse_launch_mode(launch_mode_raw) if launch_mode_raw else None
        server_config = resolve_server_config_from_request(
            request.POST,
            launch_mode or instance.launch_mode,
            instance.model_name,
        )
        change_options(
            instance,
            port=port,
            launch_mode=launch_mode,
            server_config=server_config,
            restart=restart_after,
        )

        if restart_after:
            messages.info(
                request,
                f"Instance {instance.model_name} updated; restarting on port {instance.port}.",
            )
        else:
            messages.success(
                request,
                f"Configuration updated for {instance.model_name} (port {instance.port}).",
            )
    except (ValueError, InstanceSlotBusy) as exc:
        messages.error(request, str(exc))
    except Exception as exc:
        messages.error(request, f"Failed to update instance: {exc}")

    return redirect('servers')


@login_required
@require_POST
def fast_generation_view(request, instance_id):
    """Follow the advice about the fast generation of a model, or hide it."""
    instance = get_object_or_404(InferenceInstance, id=instance_id)
    choice = request.POST.get('choice', '')
    try:
        if choice == 'hide':
            mtp_advice.hide(instance)
            messages.success(request, f"This advice is hidden for {instance.model_name}.")
        else:
            mtp_advice.follow(instance, choice)
            messages.success(request, f"Fast generation is {choice} for {instance.model_name}.")
    except (ValueError, InstanceSlotBusy) as exc:
        messages.error(request, str(exc))
    return redirect('servers')


@login_required
@require_POST
def lifecycle_view(request, instance_id):
    instance = get_object_or_404(InferenceInstance, id=instance_id)
    try:
        change_lifecycle(
            instance,
            request.POST.get('lifecycle_mode', ''),
            (request.POST.get('idle_minutes') or '').strip(),
        )
    except (ValueError, InstanceSlotBusy) as exc:
        messages.error(request, str(exc))
    return redirect('servers')


@login_required
@require_POST
def memory_view(request, instance_id):
    instance = get_object_or_404(InferenceInstance, id=instance_id)
    try:
        change_memory(instance, request.POST.get('memory', ''))
    except (ValueError, InstanceSlotBusy) as exc:
        messages.error(request, str(exc))
    return redirect('servers')


@login_required
@require_POST
def check_model_view(request, instance_id):
    instance = get_object_or_404(InferenceInstance, id=instance_id)
    if not ask_check(instance):
        messages.error(request, "Turn this model on first. Only a model that chats can be checked.")
    return redirect('servers')


@login_required
def restart_instance_view(request, instance_id):
    if request.method != 'POST':
        return redirect('servers')

    instance = get_object_or_404(InferenceInstance, id=instance_id)
    try:
        restart_instance_in_background(instance)
        messages.info(
            request,
            f"Restarting {instance.model_name} on port {instance.port}.",
        )
    except (ValueError, InstanceSlotBusy) as exc:
        messages.error(request, str(exc))
    except Exception as exc:
        messages.error(request, f"Failed to restart instance: {exc}")

    return redirect('servers')


@login_required
def delete_instance_view(request, instance_id):
    if request.method == 'POST':
        instance = get_object_or_404(InferenceInstance, id=instance_id)
        model_name = instance.model_name
        port = instance.port
        try:
            delete_instance(instance, timeout_seconds=USER_ACTION_SLOT_WAIT_SECONDS)
            messages.success(
                request,
                f"Instance {model_name} (port {port}) deleted.",
            )
        except Exception as e:
            messages.error(
                request,
                f"Failed to delete instance: {str(e)}",
            )

    return redirect('servers')


# Logs View API / AJAX page
@login_required
def logs_view(request, model_name, port):
    try:
        validate_model_folder_name(model_name)
    except ValueError:
        messages.error(request, "Invalid model name.")
        return redirect('servers')

    logs = get_instance_logs(model_name, port)
    if not logs.strip() or logs == "Log file not found.":
        logs = "Nothing yet. The log is written when the model starts."

    if request.headers.get('x-requested-with') == 'XMLHttpRequest':
        return JsonResponse({'logs': logs})
        
    return render(request, 'orchestrator/logs.html', {
        'model_name': model_name,
        'port': port,
        'logs': logs,
    })


@login_required
def benchmark_view(request):
    instances = InferenceInstance.objects.filter(
        status="RUNNING",
        launch_mode__in=["TEXT", "MULTIMODAL"],
    ).order_by("-created_at")
    servers = [(instance, specialized_models(instance.server_config)) for instance in instances]
    runs = list(BenchmarkRun.objects.filter(parent_run__isnull=True).select_related("instance")[:50])
    selected_instance_id = request.GET.get("instance_id", "")

    return render(request, "orchestrator/benchmark.html", {
        "running_instances": servers,
        "rows": [run_row(run) for run in runs[:20]],
        "speeds": speed_by_model(run for run in runs if run.status == "COMPLETED"),
        "presets": PRESETS,
        "default_preset": DEFAULT_PRESET,
        "conversation_presets": CONVERSATION_PRESETS,
        "selected_instance_id": selected_instance_id,
        "gateway_port": settings.NADIR_GATEWAY_PORT,
        "max_requests_per_scenario": BENCHMARK_MAX_REQUESTS_PER_SCENARIO,
        "benchmark_endpoint_enabled": settings.NADIR_BENCHMARK_ENDPOINT_ENABLED,
    })


@login_required
def start_benchmark_view(request):
    if request.method != "POST":
        return redirect("benchmark")

    try:
        form_data = parse_benchmark_form(request.POST)
        run = start_benchmark(
            target_type=form_data["target_type"],
            instance_id=form_data["instance_id"],
            host=form_data["host"],
            port=form_data["port"],
            model_id=form_data["model_id"],
            params=form_data["params"],
            benchmark_kind=form_data["benchmark_kind"],
            specialized=form_data["specialized"],
        )
        messages.success(
            request,
            f"{kind_label(run)} benchmark #{run.id} started against {run.endpoint_url}.",
        )
        return redirect("benchmark_detail", run_id=run.id)
    except ValueError as exc:
        messages.error(request, str(exc))
    except Exception as exc:
        messages.error(request, f"Failed to start benchmark: {exc}")

    return redirect("benchmark")


@login_required
def benchmark_detail_view(request, run_id: int):
    run = get_object_or_404(BenchmarkRun.objects.select_related("instance"), id=run_id)
    children = list(run.child_runs.order_by("id"))
    perf_child = next((item for item in children if item.benchmark_kind == "PERF"), None)
    quality_child = next((item for item in children if item.benchmark_kind == "QUALITY"), None)
    payload = build_benchmark_status_payload(run, perf_child, quality_child)

    return render(request, "orchestrator/benchmark_detail.html", {
        "run": run,
        "result": result_page(payload, run, children),
        "conversation": conversation_page(run.results),
        "waiting_message": benchmark_detail_phase_message(run, perf_child, quality_child),
        "live_state": {"status": payload["status"], "phase": payload["phase"]},
        "history_model_query": benchmark_history_model_query(run),
    })


@login_required
def benchmark_status_view(request, run_id: int):
    run = get_object_or_404(BenchmarkRun, id=run_id)
    perf_child = run.child_runs.filter(benchmark_kind="PERF").first()
    quality_child = run.child_runs.filter(benchmark_kind="QUALITY").first()
    return JsonResponse(build_benchmark_status_payload(run, perf_child, quality_child))


@login_required
def delete_benchmark_view(request, run_id: int):
    if request.method != "POST":
        return redirect("benchmark_history")

    try:
        delete_benchmark_run(run_id)
        messages.success(request, f"Benchmark #{run_id} deleted.")
    except ValueError as exc:
        messages.error(request, str(exc))
    except Exception:
        messages.error(request, "Failed to delete benchmark run.")

    return redirect(_safe_redirect_target(request, request.POST.get("next")))


def _safe_redirect_target(request, raw_next: str | None) -> str:
    if not raw_next:
        return reverse("benchmark_history")

    next_url = str(raw_next).strip()
    if not next_url.startswith("/") or next_url.startswith("//"):
        return reverse("benchmark_history")

    if url_has_allowed_host_and_scheme(
        next_url,
        allowed_hosts={request.get_host()},
        require_https=request.is_secure(),
    ):
        return next_url
    return reverse("benchmark_history")


@login_required
def benchmark_history_view(request):
    return render(request, "orchestrator/benchmark_history.html", history_context(request.GET))


@login_required
def benchmark_compare_view(request):
    return render(request, "orchestrator/benchmark_compare.html", compare_context(request.GET))


@login_required
def benchmark_compare_export_view(request):
    run_a_id = str(request.GET.get("run_a") or "").strip()
    run_b_id = str(request.GET.get("run_b") or "").strip()
    if not run_a_id.isdigit() or not run_b_id.isdigit():
        return JsonResponse({"error": "run_a and run_b are required."}, status=400)

    run_a = get_object_or_404(BenchmarkRun, id=int(run_a_id))
    run_b = get_object_or_404(BenchmarkRun, id=int(run_b_id))
    snapshot = build_comparison_snapshot(run_a, run_b)
    response = HttpResponse(
        json.dumps(snapshot, indent=2),
        content_type="application/json; charset=utf-8",
    )
    response["X-Content-Type-Options"] = "nosniff"
    export_filename = benchmark_compare_export_filename(run_a.id, run_b.id)
    response["Content-Disposition"] = f'attachment; filename="{export_filename}"'
    return response
