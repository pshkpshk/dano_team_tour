from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import pandas as pd
import seaborn as sns


folder = Path(__file__).resolve().parent
filename = "Датасет премиальные подписки.xlsx"
periods = ["С сентябрём", "Без сентября"]
groups = ["Баланса хватало", "Баланса не хватало"]
colors = ["#FFDD2D", "#333333"]


def read_data():
    locations = [folder, Path.cwd(), folder.parent, Path.home() / "Downloads"]
    path = next((p / filename for p in locations if (p / filename).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Положи {filename} рядом с uhod.py")

    columns = [
        "id_client", "dt", "grade", "enable_dttm", "disable_dttm",
        "balance_bucket_on_enable", "subscription_reason_first_month"
    ]
    df = pd.read_excel(path, usecols=columns)
    grades = ["Bronze", "Silver", "Gold", "Diamond", "Private"]
    df = df[df["grade"].isin(grades)].copy()
    df["rank"] = df["grade"].map(dict(zip(grades, range(1, 6))))
    df["dt"] = pd.to_datetime(df["dt"])
    df["start"] = pd.to_datetime(df["enable_dttm"])

    # 5999 в этой базе означает, что дата окончания ещё не наступила.
    end = df["disable_dttm"].astype(str)
    df["end"] = pd.to_datetime(end.mask(end.str.startswith("5999"), "2099-01-01"),
                               format="mixed")

    # Исключаем ту же серию льготных подключений, что и в основном исследовании.
    series = df["start"].between("2026-06-15 07:45", "2026-06-15 07:55", inclusive="left")
    benefit = df["subscription_reason_first_month"].eq("Прочие виды льгот")
    excluded = df.loc[series & benefit, "id_client"]
    df = df[~df["id_client"].isin(excluded)].copy()

    # На конец каждого месяца оставляем старший из действующих грейдов.
    step = pd.offsets.MonthBegin(1)
    boundary = df["dt"] + step
    active = df[(df["start"] < boundary) & (df["end"] >= boundary)]
    keys = ["id_client", "dt"]
    active = active.sort_values(keys + ["rank", "start"]).drop_duplicates(keys, keep="last")

    months = pd.date_range("2026-06-01", "2026-10-01", freq="MS")
    if not months.isin(active["dt"]).all():
        raise ValueError("Для расчёта нужны все месяцы с июня по октябрь 2026 года")

    # Сначала берём все пять уровней следующего месяца, включая Bronze и Silver.
    # Благодаря этому понижение грейда не считается полным уходом.
    future = active[keys + ["grade"]].rename(columns={"grade": "next_grade"})
    future["dt"] = future["dt"] - step

    # Июньские признаки дают исход июля, сентябрьские дают исход октября.
    now = active[active["dt"].isin(months[:-1]) & active["grade"].isin(["Gold", "Diamond"])]
    data = now.merge(future, on=keys, how="left", validate="one_to_one")
    data["outcome_month"] = data["dt"] + step
    data["left"] = data["next_grade"].isna()

    # Стаж больше шести месяцев, без ограничений на историю грейда.
    data["balance"] = pd.to_numeric(data["balance_bucket_on_enable"], errors="coerce")
    tenure_ok = data["start"] + pd.DateOffset(months=6) < data["outcome_month"]
    data = data[tenure_ok & data["balance"].notna()].copy()

    # Категория 5 начинается от 5 млн рублей, категория 6 от 10 млн.
    threshold = data["grade"].map({"Gold": 5, "Diamond": 6})
    data["group"] = (data["balance"] >= threshold).map({True: groups[0], False: groups[1]})
    return data


def summarize(data):
    rows = []
    without_september = data[data["outcome_month"].dt.month != 9]
    for period, frame in zip(periods, [data, without_september]):
        for group in groups:
            left = frame.loc[frame["group"] == group, "left"]
            total = len(left)
            exits = int(left.sum())
            if not total:
                raise ValueError(f"Нет наблюдений для группы {group}, {period}")
            rows.append([period, group, exits, total, 100 * exits / total])
    return pd.DataFrame(rows, columns=["period", "group", "exits", "total", "percent"])


def draw(table):
    # При отсутствии фирменных шрифтов используем системные с кириллицей.
    for directory in [folder / "fonts", folder.parent / "T_Sans_Слайды" / "fonts"]:
        for file in directory.glob("*.ttf"):
            font_manager.fontManager.addfont(str(file))

    available = {font.name for font in font_manager.fontManager.ttflist}
    def choose(*names):
        return next((name for name in names if name in available), "DejaVu Sans")

    title_font = choose("T-Sans", "Tinkoff Sans", "TinkoffSans", "Arial")
    font = choose("NeueHaasUnicaW1G-Regular", "Neue Haas Unica W1G", "Arial")

    sns.set_theme(style="white", font=font, rc={
        "figure.facecolor": "#FAF7EF", "axes.facecolor": "#FAF7EF",
        "text.color": "black", "xtick.color": "black", "legend.frameon": False
    })
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.subplots_adjust(left=.045, right=.955, bottom=.145, top=.753)
    fig.text(.5, .928, "Полный уход за месяц", ha="center", va="center",
             family=title_font, fontsize=28, weight="bold")
    fig.legend([Patch(facecolor=c) for c in colors], groups, loc="center",
               bbox_to_anchor=(.5, .823), ncol=2, fontsize=19,
               columnspacing=2, handlelength=1, handletextpad=.48)

    sns.barplot(data=table, x="period", y="percent", hue="group",
                order=periods, hue_order=groups, palette=colors, width=.78, gap=.08,
                saturation=1, errorbar=None, linewidth=0, legend=False, ax=ax)

    ax.set(xlabel="", ylabel="", yticks=[], ylim=(0, table["percent"].max() * 1.36))
    sns.despine(ax=ax, left=True)
    ax.spines["bottom"].set_color("#AAA69B")
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(axis="x", length=0, pad=13)
    for label in ax.get_xticklabels():
        label.set_family(title_font)
        label.set_weight("medium")
        label.set_fontsize(21)

    # В знаменателе число наблюдений «клиент за месяц».
    counts = table.set_index(["period", "group"])
    for group, bars in zip(groups, ax.containers):
        for period, bar in zip(periods, bars):
            row = counts.loc[(period, group)]
            point = (bar.get_x() + bar.get_width() / 2, bar.get_height())
            percent = f"{row.percent:.2f}%".replace(".", ",")
            count = f"{int(row.exits)} из {int(row.total):,}".replace(",", " ")
            ax.annotate(percent, point, xytext=(0, 30), textcoords="offset points",
                        ha="center", va="bottom", family=title_font, fontsize=28, weight="bold")
            ax.annotate(count, point, xytext=(0, 7), textcoords="offset points",
                        ha="center", va="bottom", family=font, fontsize=17)

    fig.savefig(folder / "uhod.png", dpi=150, facecolor="#FAF7EF")
    plt.show()


if __name__ == "__main__":
    data = read_data()
    table = summarize(data)
    print(table.round(2).to_string(index=False))
    draw(table)
