# Dataset

`road_accident_2019_2025.zip` holds one CSV of **140,828 road accident records in Thailand, 2019–2025**, with 40 columns: date, time, province, road, weather, vehicles involved, accident type, casualties and presumed cause.

Source: road accident open data from Thailand's Ministry of Transport ([datagov.mot.go.th](https://datagov.mot.go.th)). The column names were translated to English, and the accident types were grouped into 5 risk classes (`risk_class`).

| risk_class | records |
|---|---|
| Run-off-road | 83,593 |
| Rear-end | 46,551 |
| Head-on | 6,833 |
| Side-impact/Intersection | 2,182 |
| Pedestrian | 1,669 |

Read it directly with pandas: `pd.read_csv("road_accident_2019_2025.zip")`.
