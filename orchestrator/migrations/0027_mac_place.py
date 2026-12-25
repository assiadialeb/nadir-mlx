from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('orchestrator', '0026_mac_permission'),
    ]

    operations = [
        migrations.AddField(
            model_name='maclink',
            name='place',
            field=models.JSONField(blank=True, default=dict),
        ),
    ]
