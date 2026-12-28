# 07 · Opposition report: Spain, before the Euro 2024 final

**Question:** written as England's analyst before the final, what does a coach need to know about Spain, and does it hold up when the final is played?

**Answer:** the report is a 4-page PDF: [`outputs/spain_opposition_report.pdf`](outputs/spain_opposition_report.pdf). It was written only from Spain's six matches before the final. The final was then used once, as a held-out test of every metric in the report.

- Spain's six-match average was closer to their final than the no-scouting forecast (the tournament's median team) on **11 of 17** metrics. The median error was **0.76 against 1.00**, in units of the spread between teams.
- **Style measures held:** possession, field tilt, press intensity (PPDA), counterpressing, xG for and against, shot and cross volumes, set-piece xG against, line-to-ball gap. Each is built from many events per match.
- **Small counts and side preferences did not:** high turnovers, shots after them, set-piece xG for, short goal kicks, xT shares by channel. They swing from match to match, which is what Liu et al. (2016) report for match-to-match variation in team performance indicators.
- **The weak spot held:** 52% of the non-penalty xG Spain conceded before the final came from corners and free kicks; in the final, 78%.

## Why it looks the way it does

- **Game plan first.** In a survey of 46 elite coaches, 91% said their coaching philosophy shapes which KPIs they use (Wright, Atkins & Jones, 2012). Page 1 is five facts and four actions for England, and the charts come after.
- **Every number against the field.** Each metric is shown against all 24 teams, with England marked, so the reader sees what is unusual about Spain rather than a raw count.
- **Sample size on the page.** The report says where it rests on few observations: six matches, two weak opponents (Georgia, Albania), 53 frames for one line-height zone.

## Data and definitions

Hudl StatsBomb open data, Euro 2024: events and 360 frames for all 51 matches (about 560 MB, not committed). [`metrics.py`](metrics.py) builds one row per team per match; [`build_table.py`](build_table.py) runs it over the tournament.

| Metric | Definition | Source |
|---|---|---|
| PPDA | Opponent completed passes in their own 60% / tackles, interceptions, fouls, blocks and "dribbled past" outside the team's own 40% | StatsBomb (Hudl glossary) |
| High turnovers | Possessions the team starts within 40 m of the opponent's goal | StatsBomb |
| Counterpressures | Pressures within 5 s of losing the ball (StatsBomb's `counterpress` flag) | StatsBomb; concept and value: Bauer & Anzer (2021) |
| Field tilt | Team's share of all final-third passes in the match | common public definition |
| Progression | xT added by successful passes, crosses and carries, per 90 | Singh (2018), fitted in [02](../02-value-models/) |
| Line height and gap | At opponent open-play passes: deepest visible outfield defender's distance from his goal, and the ball-to-line gap | 360 frames; idea from [03](../03-tracking/) |
| xG | StatsBomb xG, penalties excluded | StatsBomb |

**360 visibility.** A 360 frame shows only what the broadcast camera saw. A frame is used for line height only when the visible area reaches at least 5 m behind the deepest visible defender. Otherwise a deeper, unseen defender could be missed. The same issue in tracking data is measured in [06](../06-skillcorner-broadcast/).

## Key findings in the report

| | Spain, six matches | Rank of 24 | England |
|---|---|---|---|
| Share of passes | 57% | 4th | 58% |
| Field tilt | 64% | 3rd | 60% |
| PPDA | 8.6 | 5th most intense | 13.8 |
| Counterpressures per match | 31 | 4th | 26 |
| High turnovers per match | 4.3 | 2nd | 2.3 |
| Ball-to-line gap (median) | 12.5 m | 2nd smallest | 15.5 m |
| Share of xG against from corners and free kicks | 52% | | |

The top progressors are Lamine Yamal (0.40 xT per 90) and Nico Williams (0.29), well ahead of the next player (Pedri, 0.23).

![Profile](outputs/profile.png)

![Validation](outputs/validation.png)

## What I'd change with more time

- A second opponent, to check that the method generalises and that England is not the only reader it suits.
- Video clips for each of the five points. Coaches receive opposition video more than numbers: 68% in Wright et al. (2012).
- Bootstrap intervals over matches for each metric instead of the min–max range.

## Run it

```bash
python 07-opposition-report/build_table.py   # downloads nothing; expects the StatsBomb files in data/sb_euro2024/
python 07-opposition-report/report.py
python 07-opposition-report/build_pdf.py     # needs Microsoft Edge for the PDF
```

To get the data: `matches.parquet` from statsbombpy (competition 55, season 282), plus `events/{id}.json` and `three-sixty/{id}.json` for each match from the [StatsBomb open-data repository](https://github.com/statsbomb/open-data).

## Sources

- Hudl StatsBomb open data; StatsBomb definitions of PPDA, high turnovers and counterpressure ([Hudl glossary](https://support.hudl.com/s/article/passes-defensive-action?language=en_US&topic=Statsbomb_Global_Football_Data_Glossary)).
- Bauer, P. & Anzer, G. (2021). Data-driven detection of counterpressing in professional football. *Data Mining and Knowledge Discovery* 35, 2009–2049. [doi:10.1007/s10618-021-00763-7](https://link.springer.com/article/10.1007/s10618-021-00763-7)
- Liu, H., Gómez, M.-Á., Gonçalves, B. & Sampaio, J. (2016). Technical performance and match-to-match variation in elite football teams. *Journal of Sports Sciences*.
- Singh, K. (2018). [Introducing Expected Threat (xT)](https://karun.in/blog/expected-threat.html).
- Wright, C., Atkins, S. & Jones, B. (2012). An analysis of elite coaches' engagement with performance analysis services. *International Journal of Performance Analysis in Sport* 12(2), 436–451.
