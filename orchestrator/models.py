import uuid
from decimal import Decimal

from django.db import models
from django.db.models.functions import Lower


from orchestrator.protection import is_own, own_title


class ModelDownload(models.Model):
    STATUS_CHOICES = [
        ('DOWNLOADING', 'Downloading'),
        ('COMPLETED', 'Completed'),
        ('FAILED', 'Failed'),
    ]

    repo_id = models.CharField(max_length=255, unique=True)
    local_path = models.CharField(max_length=512)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='DOWNLOADING')
    error_message = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.repo_id} ({self.status})"


class _OfThisMac(models.Manager):
    def get_queryset(self):
        return super().get_queryset().filter(mac__isnull=True)


class _WithoutStandIns(_OfThisMac):
    def get_queryset(self):
        return super().get_queryset().filter(stand_in_for__isnull=True)


class InferenceInstance(models.Model):
    STATUS_CHOICES = [
        ('LOADING', 'Loading'),
        ('RUNNING', 'Running'),
        ('STOPPED', 'Stopped'),
        ('FAILED', 'Failed'),
    ]
    LAUNCH_MODE_CHOICES = [
        ('TEXT', 'Text'),
        ('MULTIMODAL', 'Multimodal'),
        ('EMBEDDING', 'Embedding'),
        ('RERANKER', 'Reranker'),
        ('IMAGE', 'Image'),
        ('TTS', 'TTS'),
        ('STT', 'STT'),
    ]

    model_name = models.CharField(max_length=255)
    port = models.IntegerField()
    launch_mode = models.CharField(
        max_length=20,
        choices=LAUNCH_MODE_CHOICES,
        default='TEXT',
    )
    server_config = models.JSONField(default=dict, blank=True)
    pid = models.IntegerField(null=True, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='LOADING')
    health_status = models.CharField(
        max_length=20,
        choices=[
            ('HEALTHY', 'Healthy'),
            ('DEGRADED', 'Degraded'),
            ('DOWN', 'Down'),
            ('UNKNOWN', 'Unknown'),
        ],
        default='UNKNOWN',
        blank=True,
    )
    last_health_check_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    stopped_at = models.DateTimeField(null=True, blank=True)
    last_used_at = models.DateTimeField(
        null=True,
        blank=True,
        help_text="Last gateway-proxied request time (UTC); used for idle offload.",
    )
    DESIRED_STATE_RUNNING = 'running'
    DESIRED_STATE_STOPPED = 'stopped'
    desired_state = models.CharField(
        max_length=10,
        choices=[
            (DESIRED_STATE_RUNNING, 'Running'),
            (DESIRED_STATE_STOPPED, 'Stopped'),
        ],
        default=DESIRED_STATE_RUNNING,
        help_text="Operator/system intent; watchdog and reconcile never override 'stopped'.",
    )
    stopping_since = models.DateTimeField(
        null=True,
        blank=True,
        help_text="Set while a stop is in progress; considered abandoned after a timeout.",
    )
    stand_in_for = models.ForeignKey(
        "self",
        null=True,
        blank=True,
        on_delete=models.CASCADE,
        help_text="Takes the requests of this row while its model is replaced (MLX-223).",
    )

    # A model of a helper (MLX-226). Only ``anywhere`` and the two lists below give these rows.
    mac = models.ForeignKey("MacLink", null=True, blank=True, on_delete=models.CASCADE, related_name="engines")
    # Its number there, the facts that need its files, and the names that it had here.
    elsewhere = models.JSONField(default=dict, blank=True)
    # The first Mac that had the same model: this row is one more engine for its names.
    same_as = models.ForeignKey("self", null=True, blank=True, on_delete=models.SET_NULL, related_name="twins")
    problem = models.TextField(blank=True, default="")
    # Run by several Macs together (MLX-294): the layers of each one, this Mac first, and the links of the others.
    shared = models.JSONField(default=dict, blank=True)
    # It started with its large tables on the disk (MLX-298): the bytes ``missing`` then, 0 when the user chose it.
    economy = models.JSONField(default=dict, blank=True)

    objects = _WithoutStandIns()
    every = _OfThisMac()
    anywhere = models.Manager()

    @classmethod
    def answering(cls):
        """The rows that the gateway can use. A stand-in counts from its first answer until its row runs the same model."""
        is_replaced = models.Q(stand_in_for__status="RUNNING", stand_in_for__model_name=models.F("model_name"))
        return cls._with_names().filter(
            models.Q(stand_in_for__isnull=True) | models.Q(status="RUNNING") & ~is_replaced
        )

    @classmethod
    def named(cls):
        """The models whose names the apps can ask for, on every Mac."""
        return cls._with_names().filter(stand_in_for__isnull=True)

    @classmethod
    def _with_names(cls):
        return cls.anywhere.filter(models.Q(mac__isnull=True) | models.Q(same_as__isnull=True, problem=""))

    def engines_of_helpers(self):
        """The helpers that answer now with this model, those that have it in memory first."""
        if self.shared:
            return []  # Each of them has only a part.
        rows = InferenceInstance.anywhere.filter(
            models.Q(pk=self.pk) | models.Q(same_as=self), mac__is_here=True, mac__is_aside=False, problem="",
        )
        return sorted(rows.select_related("mac"), key=lambda row: row.status != "RUNNING")

    @property
    def facts(self):
        return self.elsewhere["facts"]

    def __str__(self):
        return f"{self.model_name} on port {self.port} ({self.launch_mode}, PID: {self.pid})"


class ModelReplacement(models.Model):
    """The real model behind a configuration changed, on this date. The former one can come back (MLX-223)."""

    WORKING, DONE, FAILED = "WORKING", "DONE", "FAILED"

    instance = models.ForeignKey(InferenceInstance, on_delete=models.CASCADE, related_name="replacements")
    at = models.DateTimeField(auto_now_add=True)
    new_model = models.CharField(max_length=255)
    former_model = models.CharField(max_length=255)
    former_mode = models.CharField(max_length=20)
    former_config = models.JSONField(default=dict)
    state = models.CharField(max_length=10, default=WORKING)
    problem = models.TextField(blank=True)

    class Meta:
        ordering = ["-id"]

    def __str__(self) -> str:
        return f"{self.former_model} → {self.new_model}"


PROTECTION_WORDS = {
    "personal": "Personal data", "secrets": "Secret", "words": "Forbidden word", "size": "Too long",
    "warn": "seen", "mask": "hidden", "block": "blocked",
}


class GatewayRequestMetric(models.Model):
    """Per-request gateway timing (TTFT, prefill, cache) for local diagnostics."""

    request_id = models.CharField(max_length=64, db_index=True)
    endpoint = models.CharField(max_length=128)
    alias = models.CharField(max_length=255, blank=True, default="")
    instance = models.ForeignKey(
        InferenceInstance,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="gateway_request_metrics",
    )
    stream = models.BooleanField(default=False)
    started_at = models.DateTimeField(db_index=True)
    queue_wait_ms = models.FloatField(null=True, blank=True)
    wake_ms = models.FloatField(null=True, blank=True)
    cold_start = models.BooleanField(default=False)
    prefill_ms = models.FloatField(null=True, blank=True)
    ttft_ms = models.FloatField(null=True, blank=True)
    visible_ttft_ms = models.FloatField(null=True, blank=True)
    generation_ms = models.FloatField(null=True, blank=True)
    total_ms = models.FloatField(null=True, blank=True)
    prompt_tokens = models.IntegerField(null=True, blank=True)
    completion_tokens = models.IntegerField(null=True, blank=True)
    cached_prompt_tokens = models.IntegerField(null=True, blank=True)
    prefill_tokens_per_s = models.FloatField(null=True, blank=True)
    generation_tokens_per_s = models.FloatField(null=True, blank=True)
    error_code = models.CharField(max_length=64, blank=True, default="")
    # The protection rules that acted: "rule:action:side", never what they found (MLX-186).
    protection = models.CharField(max_length=255, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-started_at", "-id"]

    def __str__(self) -> str:
        return f"GatewayTiming {self.request_id} alias={self.alias}"

    @property
    def summary_note(self) -> str:
        """What the gateway did with a long conversation, for the user (MLX-213)."""
        found = next((note.split(":")[1:] for note in self.protection.split(",") if note.startswith("summary:")), None)
        if found is None:
            return ""
        what, *numbers = found
        if what == "written" and len(numbers) == 3:
            return "Written: {} tokens read, {} written, {} s".format(*numbers)
        return what.capitalize()

    @property
    def protection_notes(self) -> list[str]:
        """What the protection rules did, for the user. His own rules have their present name."""
        shown = []
        for note in self.protection.split(","):
            rule, *did = note.split(":")
            name = own_title(rule) if is_own(rule) else PROTECTION_WORDS.get(rule, rule)
            if len(did) == 2:
                shown.append("{} {} in the {}".format(name, *(PROTECTION_WORDS.get(part, part) for part in did)))
        return [*shown, "And other rules"] if self.protection.endswith(",more") else shown


class WithBudget(models.Model):
    """What a person or a group can use in a calendar month (MLX-207). Empty: no limit."""

    budget = models.DecimalField(max_digits=16, decimal_places=2, null=True, blank=True)
    # Otherwise in money.
    budget_in_tokens = models.BooleanField(default=False)
    # Otherwise the Usage page warns, and nothing is refused.
    budget_refuses = models.BooleanField(default=False)

    class Meta:
        abstract = True


class PeopleGroup(WithBudget):
    """A team, and the models that it can use (MLX-205)."""

    name = models.CharField(max_length=100)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = [Lower("name")]
        constraints = [models.UniqueConstraint(Lower("name"), name="people_group_name")]

    def __str__(self) -> str:
        return self.name


class GroupModel(models.Model):
    """A model name that a group can use, in lower case: the gateway ignores the case of the names."""

    group = models.ForeignKey(PeopleGroup, on_delete=models.CASCADE, related_name="models")
    name = models.CharField(max_length=255)

    class Meta:
        ordering = ["name"]
        constraints = [models.UniqueConstraint(fields=["group", "name"], name="group_model_once")]

    def __str__(self) -> str:
        return self.name


class Person(WithBudget):
    """Somebody, or an app, that uses the gateway with its own keys (MLX-205)."""

    name = models.CharField(max_length=100)
    is_app = models.BooleanField(default=False)
    # False: suspended. The keys stay, and are refused.
    is_active = models.BooleanField(default=True)
    groups = models.ManyToManyField(PeopleGroup, through="GroupMember", related_name="people")
    main_group = models.ForeignKey(
        PeopleGroup, null=True, blank=True, on_delete=models.SET_NULL, related_name="main_people",
    )
    # Empty: no limit (MLX-207).
    requests_at_once = models.PositiveSmallIntegerField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = [Lower("name")]
        constraints = [models.UniqueConstraint(Lower("name"), name="person_name")]

    def __str__(self) -> str:
        return self.name


class GroupMember(models.Model):
    """A person in a group."""

    person = models.ForeignKey(Person, on_delete=models.CASCADE)
    group = models.ForeignKey(PeopleGroup, on_delete=models.CASCADE)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["person", "group"], name="group_member_once")]

    def __str__(self) -> str:
        return f"{self.person_id} in {self.group_id}"


class PersonKey(models.Model):
    """A key of a person. Only its fingerprint is kept."""

    person = models.ForeignKey(Person, on_delete=models.CASCADE, related_name="keys")
    name = models.CharField(max_length=100)
    fingerprint = models.CharField(max_length=64, unique=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]

    def __str__(self) -> str:
        return self.name


class PeopleChange(models.Model):
    """The journal of the People page: who, what, when."""

    at = models.DateTimeField(auto_now_add=True)
    who = models.CharField(max_length=150)
    what = models.TextField()

    class Meta:
        ordering = ["-id"]

    def __str__(self) -> str:
        return self.what


class UsageLine(models.Model):
    """What a request used, or the totals of a day. Numbers only: no text (MLX-206).

    The person, the key and the group are kept by number, without a link to their row: removing a person changes no
    line, and no name stays. The numbers of removed rows are never given again.
    """

    # Its own number: a line that is sent twice to the database is written once.
    mark = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    at = models.DateTimeField()
    # Empty: the administrator.
    person = models.BigIntegerField(null=True)
    key = models.BigIntegerField(null=True)
    # The main group of the person at that time.
    group = models.BigIntegerField(null=True)
    # The Mac that answered. Empty: this one (MLX-228).
    mac = models.BigIntegerField(null=True)
    model = models.CharField(max_length=255)
    requests = models.PositiveIntegerField(default=1)
    tokens_read = models.PositiveBigIntegerField(default=0)
    # Among those read.
    tokens_cached = models.PositiveBigIntegerField(default=0)
    tokens_written = models.PositiveBigIntegerField(default=0)
    images = models.PositiveIntegerField(default=0)
    characters = models.PositiveBigIntegerField(default=0)
    milliseconds = models.PositiveBigIntegerField(default=0)
    # The engine did not give its count.
    is_estimate = models.BooleanField(default=False)
    # The number of the price at that time. Empty: free (MLX-207).
    price = models.BigIntegerField(null=True)
    is_total = models.BooleanField(default=False)

    class Meta:
        indexes = [models.Index(fields=["at"], name="usage_at")]

    def __str__(self) -> str:
        return f"{self.model} at {self.at:%Y-%m-%d %H:%M}"


class ToolAction(models.Model):
    """An action that Nadir ran for an app. Never what was sent or received (MLX-255)."""

    at = models.DateTimeField()
    # Numbers, as in ``UsageLine``. Empty: the administrator.
    person = models.BigIntegerField(null=True)
    key = models.BigIntegerField(null=True)
    model = models.CharField(max_length=255)
    server = models.CharField(max_length=64)
    tool = models.CharField(max_length=255)
    milliseconds = models.PositiveBigIntegerField()
    has_failed = models.BooleanField(default=False)

    def __str__(self) -> str:
        return f"{self.server} {self.tool} at {self.at:%Y-%m-%d %H:%M}"


class ModelPrice(models.Model):
    """The price of a model name, in lower case. It is never changed nor deleted: the last one is used (MLX-207)."""

    name = models.CharField(max_length=255)
    # For one million tokens.
    read = models.DecimalField(max_digits=12, decimal_places=4, null=True)
    cached = models.DecimalField(max_digits=12, decimal_places=4, null=True)
    written = models.DecimalField(max_digits=12, decimal_places=4, null=True)
    image = models.DecimalField(max_digits=12, decimal_places=4, null=True)
    # For one million characters spoken.
    characters = models.DecimalField(max_digits=12, decimal_places=4, null=True)
    # For one hour of recording.
    hour = models.DecimalField(max_digits=12, decimal_places=4, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        return f"{self.name}, price {self.pk}"

    def amounts(self) -> dict[str, Decimal | None]:
        return {name: getattr(self, name) for name in ("read", "cached", "written", "image", "characters", "hour")}


class Currency(models.Model):
    """The currency of all the prices. One row at most: euro without it (MLX-207)."""

    code = models.CharField(max_length=3)

    def __str__(self) -> str:
        return self.code


class GatewayBatchFile(models.Model):
    """OpenAI-compatible file object (``purpose=batch`` only in MVP)."""

    file_id = models.CharField(max_length=128, unique=True, db_index=True)
    purpose = models.CharField(max_length=32)
    filename = models.CharField(max_length=512)
    bytes = models.BigIntegerField()
    storage_name = models.CharField(max_length=64)
    # Who made it. Empty: the administrator.
    person = models.ForeignKey(Person, null=True, blank=True, on_delete=models.CASCADE, related_name="batch_files")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]

    def __str__(self) -> str:
        return f"{self.file_id} ({self.purpose})"


class GatewayBatchJob(models.Model):
    """Local OpenAI Batch job (chat completions JSONL)."""

    STATUS_VALIDATING = "validating"
    STATUS_IN_PROGRESS = "in_progress"
    STATUS_COMPLETED = "completed"
    STATUS_FAILED = "failed"
    STATUS_CANCELLING = "cancelling"
    STATUS_CANCELLED = "cancelled"
    STATUS_CHOICES = [
        (STATUS_VALIDATING, "Validating"),
        (STATUS_IN_PROGRESS, "In progress"),
        (STATUS_COMPLETED, "Completed"),
        (STATUS_FAILED, "Failed"),
        (STATUS_CANCELLING, "Cancelling"),
        (STATUS_CANCELLED, "Cancelled"),
    ]

    batch_id = models.CharField(max_length=128, unique=True, db_index=True)
    # Who made it. Empty: the administrator.
    person = models.ForeignKey(Person, null=True, blank=True, on_delete=models.CASCADE, related_name="batch_jobs")
    input_file = models.ForeignKey(
        GatewayBatchFile,
        on_delete=models.PROTECT,
        related_name="batch_jobs_as_input",
    )
    output_file = models.ForeignKey(
        GatewayBatchFile,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="batch_jobs_as_output",
    )
    error_file = models.ForeignKey(
        GatewayBatchFile,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="batch_jobs_as_errors",
    )
    endpoint = models.CharField(max_length=128)
    completion_window = models.CharField(max_length=16, default="24h")
    status = models.CharField(max_length=32, choices=STATUS_CHOICES, default=STATUS_VALIDATING)
    errors = models.JSONField(null=True, blank=True)
    request_counts = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    in_progress_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    cancelled_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at", "-id"]

    def __str__(self) -> str:
        return f"{self.batch_id} ({self.status})"


class BenchmarkRun(models.Model):
    TARGET_CHOICES = [
        ("INSTANCE", "MLX instance"),
        ("ENDPOINT", "Custom endpoint"),
    ]
    BENCHMARK_KIND_CHOICES = [
        ("PERF", "Performance"),
        ("QUALITY", "Quality"),
        ("COMPLETE", "Complete"),
    ]
    STATUS_CHOICES = [
        ("PENDING", "Pending"),
        ("RUNNING", "Running"),
        ("COMPLETED", "Completed"),
        ("FAILED", "Failed"),
    ]

    benchmark_kind = models.CharField(
        max_length=20,
        choices=BENCHMARK_KIND_CHOICES,
        default="PERF",
    )
    target_type = models.CharField(max_length=20, choices=TARGET_CHOICES)
    instance = models.ForeignKey(
        InferenceInstance,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="benchmark_runs",
    )
    parent_run = models.ForeignKey(
        "self",
        null=True,
        blank=True,
        on_delete=models.CASCADE,
        related_name="child_runs",
    )
    endpoint_url = models.CharField(max_length=512)
    model_id = models.CharField(max_length=255, blank=True)
    params = models.JSONField(default=dict)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="PENDING")
    results = models.JSONField(null=True, blank=True)
    error_message = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Benchmark #{self.id} ({self.status}) — {self.endpoint_url}"

    @property
    def summaries(self) -> list[dict]:
        if not self.results:
            return []
        if self.benchmark_kind in ("QUALITY", "COMPLETE"):
            return []
        summaries = []
        for entry in self.results.get("results", []):
            summary = entry.get("summary")
            if summary:
                # Older versions did not name a scenario whose requests all failed.
                summaries.append({"scenario": entry.get("scenario"), **summary})
        return summaries

    @property
    def quality_warnings(self) -> list[str]:
        """Non-fatal phase warnings stored on completed quality runs."""
        if not self.results or self.status != "COMPLETED":
            return []
        warnings = self.results.get("warnings")
        if not isinstance(warnings, list):
            return []
        return [str(item) for item in warnings if item]

    @property
    def quality_metrics(self) -> dict:
        """Normalized industry + platform metrics for quality or complete runs."""
        if not self.results:
            return {}
        if self.benchmark_kind == "QUALITY":
            return self.results.get("metrics", {})
        if self.benchmark_kind == "COMPLETE":
            return self.results.get("quality_summary", {})
        return {}


class MacLink(models.Model):
    """Another Mac that this Nadir knows by its certificate (MLX-225). It holds no secret."""

    HELPER = "HELPER"  # The other Mac runs engines for this one.
    MAIN = "MAIN"  # This Mac runs engines for the other one.

    role = models.CharField(max_length=10, choices=((HELPER, "Helper"), (MAIN, "Main")))
    name = models.CharField(max_length=60)
    address = models.CharField(max_length=255)
    port = models.PositiveIntegerField()
    # Of a helper: all those that it gives, to find it again when ``address`` does not answer any more (MLX-240).
    addresses = models.JSONField(default=list, blank=True)
    certificate = models.TextField()
    # On a helper: the main Mac has used the link.
    is_accepted = models.BooleanField(default=False)
    # A helper that answers now.
    is_here = models.BooleanField(default=False)
    # The administrator wants no new request there (MLX-228).
    is_aside = models.BooleanField(default=False)
    # The helper lets the main Mac manage its models (MLX-242). Decided there, and announced to the main Mac.
    may_manage = models.BooleanField(default=False)
    # This Mac accepts the direct cable with the other one, that nothing encrypts (MLX-297). Each Mac decides for itself.
    is_direct = models.BooleanField(default=False)
    # Of a helper: its memory, its free disk and its downloads (``macs.place.Place``).
    place = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["name", "pk"]
        constraints = [
            models.UniqueConstraint(fields=["role"], condition=models.Q(role="MAIN"), name="one_main_mac"),
        ]

    def __str__(self) -> str:
        return f"{self.name} ({self.role})"
