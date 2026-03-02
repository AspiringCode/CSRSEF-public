# Inactive Scripts

Scripts not needed for the current phase of the project. Preserved for potential future use.

| Script | Why inactive | When it would be needed |
|---|---|---|
| `generate_weak_labels.py` | All participants have real MoCA scores — no need for heuristic-generated pseudo-labels | If you had sessions with no MoCA test administered |
| `export_label_batch.py` | No annotation workflow needed — labels are manually entered in `labels.csv` | If you had a large team annotating sessions |
| `create_mock_session.py` | Real hardware data now available — synthetic data no longer needed | If testing pipeline changes without running the glasses |
| `train_context_cluster_head.py` | Unsupervised context clustering not part of current architecture | If exploring context-aware prediction as a future addition |

**Verified:** None of these scripts are imported by any other file in the project.
