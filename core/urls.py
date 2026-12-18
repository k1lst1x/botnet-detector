from django.urls import path
from django.views.generic import RedirectView

from . import engine_views, labeling_views

urlpatterns = [
    path("engine/", engine_views.jobs, name="engine_jobs"),
    path("engine/import/", engine_views.import_file, name="engine_import"),
    path("engine/collect/", engine_views.collect, name="engine_collect"),
    path("engine/jobs/<str:job_id>/", engine_views.detail, name="engine_job"),
    path("engine/jobs/<str:job_id>/status/", engine_views.status, name="engine_status"),
    path("engine/jobs/<str:job_id>/refresh/", engine_views.refresh, name="engine_refresh"),
    path("engine/jobs/<str:job_id>/analyze/", engine_views.analyze, name="engine_analyze"),
    path("engine/accounts/", engine_views.accounts, name="engine_accounts"),
    path("engine/accounts/<int:pk>/", engine_views.label, name="engine_label"),
    path("engine/groups/", engine_views.groups, name="engine_groups"),
    path("engine/groups/<int:pk>/", engine_views.group_detail, name="engine_group"),
    path("engine/labeling/", labeling_views.index, name="labeling_index"),
    path("engine/labeling/upload/", labeling_views.upload_batch, name="labeling_upload"),
    path("engine/labeling/demo/", labeling_views.create_demo, name="labeling_demo"),
    path("engine/labeling/batches/<int:pk>/", labeling_views.batch_detail, name="labeling_batch"),
    path(
        "engine/labeling/batches/<int:pk>/items/<int:item_pk>/",
        labeling_views.save_item,
        name="labeling_save_item",
    ),
    path(
        "engine/labeling/batches/<int:pk>/export/",
        labeling_views.export_batch,
        name="labeling_export_batch",
    ),
    path("engine/labeling/coordinator/", labeling_views.coordinator_create, name="labeling_coordinator_create"),
    path(
        "engine/labeling/coordinator/<int:pk>/",
        labeling_views.coordinator_detail,
        name="labeling_coordinator",
    ),
    path(
        "engine/labeling/coordinator/<int:pk>/adjudicate/",
        labeling_views.coordinator_adjudicate,
        name="labeling_coordinator_adjudicate",
    ),
    path(
        "engine/labeling/coordinator/<int:pk>/key/",
        labeling_views.coordinator_attach_or_reveal,
        name="labeling_coordinator_key",
    ),
    path(
        "engine/labeling/coordinator/<int:pk>/export/<str:fmt>/",
        labeling_views.coordinator_export,
        name="labeling_coordinator_export",
    ),
    path("", RedirectView.as_view(pattern_name="engine_jobs", permanent=False), name="home"),
]
