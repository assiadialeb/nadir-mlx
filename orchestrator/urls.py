from django.urls import path
from django.shortcuts import redirect
from . import app_access_views, app_menu_views, playground_views, settings_views, skills_views, views

def root_redirect(request):
    if request.user.is_authenticated:
        return redirect('servers')
    return redirect('login')

urlpatterns = [
    path('', root_redirect, name='root'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('app/link/', app_access_views.create_link_view, name='app_link'),
    path('app/open/<str:token>/', app_access_views.open_link_view, name='app_open'),
    path('app/menu/', app_menu_views.menu_view, name='app_menu'),
    path('app/menu/<int:instance_id>/', app_menu_views.switch_model_view, name='app_menu_switch'),
    path('servers/', views.servers_view, name='servers'),
    path('servers/state/', views.servers_state_view, name='servers_state'),
    path('playground/', playground_views.playground_view, name='playground'),
    path('playground/chat/', playground_views.chat_view, name='playground_chat'),
    path('playground/tools/run/', playground_views.run_tool_view, name='playground_tool'),
    path('playground/skills/', skills_views.skills_view, name='skills'),
    path('playground/skills/add/', skills_views.add_skill_view, name='skill_add'),
    path('playground/skills/save/', skills_views.save_skill_view, name='skill_save'),
    path('playground/skills/size/', skills_views.skills_size_view, name='skills_size'),
    path('playground/skills/<slug:name>/switch/', skills_views.switch_skill_view, name='skill_switch'),
    path('playground/skills/<slug:name>/remove/', skills_views.remove_skill_view, name='skill_remove'),
    path('models/', views.models_view, name='models'),
    path('settings/', settings_views.settings_view, name='settings'),
    path('settings/models-folder/', settings_views.change_models_folder_view, name='settings_models_folder'),
    path('settings/models-folder/status/', settings_views.models_folder_status_view, name='settings_models_status'),
    path('settings/restart/', settings_views.restart_view, name='settings_restart'),
    path('settings/keys/<slug:slug>/generate/', settings_views.generate_key_view, name='settings_key_generate'),
    path('settings/keys/<slug:slug>/remove/', settings_views.remove_key_view, name='settings_key_remove'),
    path('settings/keys/<slug:slug>/reveal/', settings_views.reveal_key_view, name='settings_key_reveal'),
    path('dashboard/', views.dashboard_view, name='dashboard'),
    path('search/', views.search_view, name='search'),
    path('download/', views.download_model_view, name='download'),
    path('models/delete/', views.delete_model_view, name='delete_model'),
    path('start/', views.start_instance_view, name='start_instance'),
    path('stop/<int:instance_id>/', views.stop_instance_view, name='stop_instance'),
    path('edit/<int:instance_id>/', views.edit_instance_view, name='edit_instance'),
    path('restart/<int:instance_id>/', views.restart_instance_view, name='restart_instance'),
    path('lifecycle/<int:instance_id>/', views.lifecycle_view, name='lifecycle'),
    path('activity/', views.activity_view, name='activity'),
    path('delete/<int:instance_id>/', views.delete_instance_view, name='delete_instance'),
    path('logs/<str:model_name>/<int:port>/', views.logs_view, name='view_logs'),
    path('benchmark/history/', views.benchmark_history_view, name='benchmark_history'),
    path('benchmark/compare/', views.benchmark_compare_view, name='benchmark_compare'),
    path('benchmark/compare/export/', views.benchmark_compare_export_view, name='benchmark_compare_export'),
    path('benchmark/<int:run_id>/delete/', views.delete_benchmark_view, name='delete_benchmark'),
    path('benchmark/', views.benchmark_view, name='benchmark'),
    path('benchmark/start/', views.start_benchmark_view, name='start_benchmark'),
    path('benchmark/<int:run_id>/', views.benchmark_detail_view, name='benchmark_detail'),
    path('benchmark/<int:run_id>/status/', views.benchmark_status_view, name='benchmark_status'),
]
