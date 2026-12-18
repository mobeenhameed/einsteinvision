"""Small pandas examples on blender_frames_merged.json (run merge script first)."""

import json
from pathlib import Path

import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parent
    merged = root / "outputs" / "scene1" / "blender_frames_merged.json"
    with open(merged, encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data["frames"])
    print("Frame-level:", df.shape)
    print(df[["frame_idx"]].head())

    df["n_vehicles"] = df["vehicles"].apply(len)
    df["n_pedestrians"] = df["pedestrians"].apply(len)
    print("\nCounts per frame (first 10 rows):")
    print(df[["frame_idx", "n_vehicles", "n_pedestrians"]].head(10))

    veh_rows = []
    for _, row in df.iterrows():
        for v in row["vehicles"]:
            veh_rows.append({"frame_idx": row["frame_idx"], **v})
    if veh_rows:
        veh_df = pd.DataFrame(veh_rows)
        print("\nVehicle detections (sample):")
        print(veh_df.head())
        if "confidence" in veh_df.columns:
            print("\nMean confidence:", veh_df["confidence"].mean())
    else:
        print("\nNo vehicle rows in this merge.")


if __name__ == "__main__":
    main()
