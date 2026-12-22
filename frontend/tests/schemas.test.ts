import { describe, expect, it } from "vitest";
import {
  ReplayResponseSchema,
  SPEED_UNIT_LABEL,
  SensorsResponseSchema,
} from "../src/api/schemas";

describe("API runtime schemas", () => {
  it("uses unverified speed unit label instead of hardcoding mph or km/h", () => {
    expect(SPEED_UNIT_LABEL).toBe("speed units (unverified)");
    expect(SPEED_UNIT_LABEL.toLowerCase()).not.toContain("mph");
    expect(SPEED_UNIT_LABEL.toLowerCase()).not.toContain("km/h");
  });

  it("accepts a valid replay payload with null missing readings in input_window", () => {
    const parsed = ReplayResponseSchema.safeParse({
      label: "historical replay, not live",
      split: "val",
      sensor_id: "773869",
      as_of: "2012-05-20 08:20:00",
      request_id: "req-123",
      input_window: {
        timestamps: ["2012-05-20 08:15:00", "2012-05-20 08:20:00"],
        speeds: [null, 62.5],
      },
      forecasts: [
        {
          sensor_id: "773869",
          horizon_minutes: 15,
          as_of: "2012-05-20 08:20:00",
          forecast_timestamp: "2012-05-20 08:35:00",
          timezone_note: "timestamps as provided, timezone not verified",
          predicted_speed: 61.2,
          congestion: {
            category: "low",
            basis: "dataset-relative, not an official traffic standard",
            threshold_version: "v1-phase5-train95",
          },
          model_name: "xgboost_p5",
          model_version: "phase5-opt-v1",
          imputed_fraction: 0.08,
          warnings: [],
          actual_observed_speed: 60.0,
        },
      ],
    });
    expect(parsed.success).toBe(true);
  });

  it("rejects mismatched response shapes", () => {
    const parsed = SensorsResponseSchema.safeParse({ count: "207", sensor_ids: [1, 2] });
    expect(parsed.success).toBe(false);
  });
});
