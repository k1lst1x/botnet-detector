from django.db import models

from .presentation import JOB_ERRORS, JOB_KINDS, JOB_STATUSES, account_card

LABELS = [("bot", "bot"), ("human", "human"), ("unknown", "unknown")]


class EngineJob(models.Model):
    """User-owned reference; job execution and raw data belong to FastAPI."""
    owner = models.ForeignKey('auth.User', on_delete=models.CASCADE, related_name='engine_jobs')
    job_id = models.CharField(max_length=36, unique=True)
    kind = models.CharField(max_length=32)
    status = models.CharField(max_length=32, default='queued')
    error = models.CharField(max_length=64, blank=True)
    title = models.CharField(max_length=200, blank=True)  # file name or search query
    source = models.ForeignKey('self', null=True, blank=True, on_delete=models.SET_NULL, related_name='analyses')
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    @property
    def is_active(self):
        return self.status not in ('completed', 'failed')

    @property
    def kind_label(self):
        return JOB_KINDS.get(self.kind, self.kind)

    @property
    def status_label(self):
        return JOB_STATUSES.get(self.status, self.status)

    @property
    def error_label(self):
        return JOB_ERRORS.get(self.error, self.error)


class EngineAccount(models.Model):
    """CRM projection, with analyst labels kept separate from model decisions."""
    owner = models.ForeignKey('auth.User', on_delete=models.CASCADE, related_name='engine_accounts')
    platform = models.CharField(max_length=16)
    external_user_id = models.CharField(max_length=256)
    username = models.CharField(max_length=256, blank=True)
    label = models.CharField(max_length=16, choices=LABELS, default='unknown')
    notes = models.TextField(blank=True)
    score = models.FloatField(null=True, blank=True)
    decision = models.CharField(max_length=32, blank=True)
    model_version = models.CharField(max_length=128, blank=True)
    source_job = models.ForeignKey(EngineJob, null=True, blank=True, on_delete=models.SET_NULL)
    queue = models.CharField(max_length=16, blank=True)
    group = models.ForeignKey('EngineGroup', null=True, blank=True, on_delete=models.SET_NULL, related_name='accounts')
    coordination_score = models.FloatField(null=True, blank=True)
    details = models.JSONField(default=dict, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-updated_at']
        constraints = [models.UniqueConstraint(fields=['owner', 'platform', 'external_user_id'], name='crm_owner_platform_external')]

    @property
    def card(self):
        return account_card(self.details, platform=self.platform, external_user_id=self.external_user_id,
                            username=self.username, decision=self.decision, score=self.score, queue=self.queue)


class EngineGroup(models.Model):
    """Coordinated group found by one analysis job (co-activity network community)."""
    owner = models.ForeignKey('auth.User', on_delete=models.CASCADE, related_name='engine_groups')
    source_job = models.ForeignKey(EngineJob, on_delete=models.CASCADE, related_name='groups')
    group_id = models.CharField(max_length=32)
    size = models.PositiveIntegerField()
    density = models.FloatField()
    mean_weight = models.FloatField()
    cohesion = models.FloatField(null=True, blank=True)
    flagged = models.BooleanField(default=False)
    members = models.JSONField(default=list)
    shared_objects = models.JSONField(default=list)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-flagged', '-size', '-mean_weight']
        constraints = [models.UniqueConstraint(fields=['source_job', 'group_id'], name='crm_job_group')]


class LabelingBatch(models.Model):
    """Owner-scoped blind XLSX workbook uploaded by a reviewer."""

    owner = models.ForeignKey("auth.User", on_delete=models.CASCADE, related_name="labeling_batches")
    title = models.CharField(max_length=200)
    filename = models.CharField(max_length=200, blank=True)
    source_xlsx = models.BinaryField()
    instructions = models.JSONField(default=list, blank=True)
    label_choices = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]


class LabelingItem(models.Model):
    """One anonymized R001–R200 profile inside a reviewer's blind batch."""

    batch = models.ForeignKey(LabelingBatch, on_delete=models.CASCADE, related_name="items")
    row_order = models.PositiveIntegerField()
    code = models.CharField(max_length=32)
    is_calibration = models.BooleanField(default=False)
    label = models.CharField(max_length=32, blank=True)
    reason = models.TextField(blank=True)
    profile_fields = models.JSONField(default=list, blank=True)
    materials = models.JSONField(default=list, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["row_order", "pk"]
        constraints = [
            models.UniqueConstraint(fields=["batch", "code"], name="labeling_batch_code")
        ]


class CoordinatorSession(models.Model):
    """Coordinator agreement, adjudication, LLM comparison, and key unblinding session."""

    owner = models.ForeignKey("auth.User", on_delete=models.CASCADE, related_name="coordinator_sessions")
    title = models.CharField(max_length=200)
    r1_filename = models.CharField(max_length=200, blank=True)
    r2_filename = models.CharField(max_length=200, blank=True)
    llm_filename = models.CharField(max_length=200, blank=True)
    key_filename = models.CharField(max_length=200, blank=True)
    r1_payload = models.JSONField(default=list)
    r2_payload = models.JSONField(default=list)
    llm_payload = models.JSONField(default=list, blank=True)
    key_payload = models.JSONField(null=True, blank=True)
    adjudications = models.JSONField(default=dict, blank=True)
    key_revealed = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
