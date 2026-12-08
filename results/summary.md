# Auto-generated results summary

## Clean test set

| system             |   acc |   macro_f1 |     ece |
|:-------------------|------:|-----------:|--------:|
| Unimodal (acc)     | 0.792 |      0.793 |   0.038 |
| Unimodal (gyr)     | 0.763 |      0.768 |   0.063 |
| Early fusion       | 0.889 |      0.892 | nan     |
| Late-avg           | 0.873 |      0.876 | nan     |
| Reliability fusion | 0.854 |      0.856 |   0.118 |

## Key degradation rows (macro-F1)

| degradation   | severity   |   Unimodal (acc) |   Unimodal (gyr) |   Early fusion |   Late-avg |   Reliability fusion |
|:--------------|:-----------|-----------------:|-----------------:|---------------:|-----------:|---------------------:|
| bias_gyr      | mild       |            0.793 |            0.252 |          0.485 |      0.428 |                0.672 |
| bias_gyr      | severe     |            0.793 |            0.051 |          0.129 |      0.067 |                0.661 |
| clean         | 0          |            0.793 |            0.768 |          0.892 |      0.876 |                0.856 |
| drop_acc      | severe     |            0.051 |            0.768 |          0.052 |      0.156 |                0.756 |
| drop_gyr      | severe     |            0.793 |            0.042 |          0.065 |      0.048 |                0.795 |
| noise_gyr     | mild       |            0.793 |            0.442 |          0.726 |      0.570 |                0.655 |
| noise_gyr     | moderate   |            0.793 |            0.132 |          0.054 |      0.339 |                0.736 |
| noise_gyr     | severe     |            0.793 |            0.081 |          0.047 |      0.136 |                0.784 |
| shift_gyr     | moderate   |            0.793 |            0.252 |          0.426 |      0.443 |                0.694 |

## Ablation (macro-F1 and deltas)

| degradation   | severity   |   late |   full |   full_minus_conflict |   full_minus_quality |   delta_conflict |   delta_quality |
|:--------------|:-----------|-------:|-------:|----------------------:|---------------------:|-----------------:|----------------:|
| bias_gyr      | mild       |  0.428 |  0.672 |                 0.615 |                0.793 |           -0.057 |           0.121 |
| bias_gyr      | severe     |  0.067 |  0.661 |                 0.538 |                0.761 |           -0.124 |           0.099 |
| clean         | 0          |  0.876 |  0.856 |                 0.860 |                0.848 |            0.004 |          -0.008 |
| drop_acc      | severe     |  0.156 |  0.756 |                 0.739 |                0.127 |           -0.016 |          -0.629 |
| drop_gyr      | severe     |  0.048 |  0.795 |                 0.795 |                0.801 |            0.000 |           0.006 |
| noise_gyr     | mild       |  0.570 |  0.655 |                 0.590 |                0.781 |           -0.065 |           0.126 |
| noise_gyr     | moderate   |  0.339 |  0.736 |                 0.647 |                0.756 |           -0.089 |           0.020 |
| noise_gyr     | severe     |  0.136 |  0.784 |                 0.768 |                0.762 |           -0.015 |          -0.022 |
| shift_gyr     | moderate   |  0.443 |  0.694 |                 0.627 |                0.783 |           -0.067 |           0.089 |

## Resource measurements

| system             |   us_per_window |   peak_ram_mb |   model_size_mb |
|:-------------------|----------------:|--------------:|----------------:|
| Reliability fusion |          117.00 |         18.10 |            0.01 |
| Unimodal (acc)     |            0.52 |          0.74 |            0.00 |
| Unimodal (gyr)     |            0.57 |          0.74 |            0.00 |
| Early fusion       |            0.78 |          1.31 |            0.01 |
