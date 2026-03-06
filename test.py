import json

TABLE_INDEX_PATH = "vector_db/table_index.json"


def main():

    with open(TABLE_INDEX_PATH, "r", encoding="utf8") as f:
        data = json.load(f)

    print("\nTotal structured rows:", len(data))
    print("\nSample rows:\n")

    for i, row in enumerate(data[:10]):

        print("Row", i + 1)
        print("Page:", row.get("page"))
        print("Region:", row.get("region"))
        print("Pure Play:", row.get("pure_play"))
        print("National Avg:", row.get("national_avg"))
        print("Raw:", row.get("raw"))
        print("-" * 60)


if __name__ == "__main__":
    main()