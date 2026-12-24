# Usage: python clean_structure.py train.csv train_structure.csv
import sys
import pandas as pd
import Levenshtein as lev

ORIGINS = ["EWR", "JFK", "LGA"]
# columns that identify a flight
KEY = ["flight_month", "flight_day", "airline_code", "flight_number",
       "planned_departure_hhmm", "aircraft_registration"]


def basic_checks(df):
    print("Duplicated IDs:", df["ID"].duplicated().sum())
    # 2024 is a leap year, so 29 Feb is valid
    dates = pd.to_datetime(dict(year=2024, month=df["flight_month"], day=df["flight_day"]),
                           errors="coerce")
    print("Invalid dates:", dates.isnull().sum())


def accuracy(column, valid):
    return column.isin(valid).sum() / column.count()


def standardize(column):
    # keep only letters, in upper case
    clean = column.str.replace(r"[^A-Za-z]", "", regex=True).str.upper()
    return clean.where(column != "Unknown", "Unknown")


def closest_code(value, valid):
    # fix typos like JJFK -> JFK
    if pd.isna(value) or value == "Unknown" or value in valid:
        return value
    candidates = [code for code in valid if lev.distance(value, code) == 1]
    if len(candidates) == 1:
        return candidates[0]
    return value


def clean_structure(df):
    df = df.copy()
    basic_checks(df)

    # valid destination codes
    is_code = df["arrival_airport"].str.fullmatch(r"[A-Z]{3}")
    destinations = sorted(df.loc[is_code, "arrival_airport"].unique())

    # clean airport codes
    for col, valid in [("departure_airport", ORIGINS), ("arrival_airport", destinations)]:
        before = accuracy(df[col], valid)
        df[col] = standardize(df[col])
        df[col] = df[col].apply(closest_code, valid=valid)
        print(col, "accuracy: {0:.1f}% -> {1:.1f}%".format(before * 100, accuracy(df[col], valid) * 100))

    # use the most common name for each airport code
    names = df.groupby("arrival_airport")["arrival_airport_name"].agg(lambda s: s.mode()[0])
    df["arrival_airport_name"] = df["arrival_airport"].map(names)

    # remove exact duplicates (ignoring ID)
    columns = [c for c in df.columns if c != "ID"]
    print("Exact duplicates:", df.duplicated(subset=columns).sum())
    df = df.drop_duplicates(subset=columns, keep="first")

    # same flight but different values
    conflicts = df[df.duplicated(subset=KEY, keep=False)]
    print("Rows in conflict:", len(conflicts), "| flights:", conflicts.groupby(KEY).ngroups)
    return df


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    cleaned = clean_structure(data)
    print("Rows:", len(data), "->", len(cleaned))
    cleaned.to_csv(sys.argv[2], index=False)