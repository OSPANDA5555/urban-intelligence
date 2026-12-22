import { afterEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { CongestionBadge } from "../src/components/common/CongestionBadge";
import { Dashboard } from "../src/pages/Dashboard";
import { Forecasting } from "../src/pages/Forecasting";
import { Sensors } from "../src/pages/Sensors";
import { ModelInformation } from "../src/pages/ModelInformation";

afterEach(() => {
  vi.restoreAllMocks();
});

const MOCK_REPLAY = {
  label: "historical replay, not live",
  split: "val",
  sensor_id: "773869",
  as_of: "2012-05-20 08:20:00",
  request_id: "req-replay-1",
  input_window: {
    timestamps: ["2012-05-20 08:15:00", "2012-05-20 08:20:00"],
    speeds: [null, 55.2],
  },
  forecasts: [
    {
      sensor_id: "773869",
      horizon_minutes: 15,
      as_of: "2012-05-20 08:20:00",
      forecast_timestamp: "2012-05-20 08:35:00",
      timezone_note: "timestamps as provided, timezone not verified",
      predicted_speed: 54.8,
      congestion: {
        category: "moderate",
        basis: "dataset-relative, not an official traffic standard",
        threshold_version: "v1-phase5-train95",
      },
      model_name: "xgboost_p5",
      model_version: "phase5-opt-v1",
      imputed_fraction: 0.15,
      warnings: ["<script>alert('xss')</script> imputed readings"],
      prediction_interval: {
        method: "split_conformal",
        nominal_level: "90%",
        measured_validation_coverage: 0.898,
        lower: 49.0,
        upper: 60.5,
      },
      actual_observed_speed: 53.9,
    },
  ],
};

describe("UI components and pages", () => {
  it("renders CongestionBadge with text, basis note, and threshold version", () => {
    render(
      <CongestionBadge
        showBasis
        congestion={{
          category: "high",
          basis: "dataset-relative, not an official traffic standard",
          threshold_version: "v1-phase5-train95",
        }}
      />
    );
    expect(screen.getByText(/High congestion/i)).toBeInTheDocument();
    expect(
      screen.getByText(/dataset-relative, not an official traffic standard \(v1-phase5-train95\)/i)
    ).toBeInTheDocument();
  });

  it("renders Unavailable in CongestionBadge when category is null", () => {
    render(
      <CongestionBadge
        congestion={{
          category: null,
          reason: "No free-flow reference",
          basis: "dataset-relative, not an official traffic standard",
          threshold_version: "v1-phase5-train95",
        }}
      />
    );
    expect(screen.getByText("Unavailable")).toBeInTheDocument();
  });

  it("renders Dashboard with honest unavailable network congestion state", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ count: 207, sensor_ids: ["773869"] }), { status: 200 })
      )
      .mockResolvedValueOnce(new Response(JSON.stringify(MOCK_REPLAY), { status: 200 }));

    render(
      <MemoryRouter>
        <Dashboard
          status={{
            connection: "ready",
            health: {
              status: "ok",
              app_version: "0.6.0",
              available_horizons: [15, 30, 60],
              startup_rss_mb: 120.5,
              models: {
                h15: { model_name: "xgboost_p5", model_version: "phase5-opt-v1", status: "ready" },
              },
            },
          }}
        />
      </MemoryRouter>
    );

    expect(screen.getByText("Unavailable")).toBeInTheDocument();
    expect(screen.getByText("15m, 30m, 60m")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("207")).toBeInTheDocument();
    });
  });

  it("submits replay forecast and renders raw timestamp, unit, warnings as plain text", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ count: 1, sensor_ids: ["773869"] }), { status: 200 })
      )
      .mockResolvedValueOnce(new Response(JSON.stringify(MOCK_REPLAY), { status: 200 }));

    render(
      <MemoryRouter>
        <Forecasting />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole("option", { name: "773869" })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Run Replay Forecast/i }));

    await waitFor(() => {
      expect(screen.getByText("2012-05-20 08:35:00")).toBeInTheDocument();
    });
    expect(screen.getAllByText(/speed units \(unverified\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/req-replay-1/)).toBeInTheDocument();
    expect(screen.getByText(/<script>alert\('xss'\)<\/script> imputed readings/)).toBeInTheDocument();
    expect(screen.getByText(/Moderate congestion/i)).toBeInTheDocument();
  });

  it("filters sensor list on Sensors page", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ count: 2, sensor_ids: ["773869", "767541"] }), { status: 200 })
    );

    render(
      <MemoryRouter>
        <Sensors />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("773869")).toBeInTheDocument();
      expect(screen.getByText("767541")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/Filter sensors by ID/i), {
      target: { value: "767" },
    });

    await waitFor(() => {
      expect(screen.queryByText("773869")).not.toBeInTheDocument();
      expect(screen.getByText("767541")).toBeInTheDocument();
    });
  });

  it("renders ModelInformation limitations and dataset notice", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          dataset: "metr-la",
          dataset_license_status: "unclear",
          input_contract: {
            window_length: 13,
            sampling_interval_minutes: 5,
            required_feature_count: 16,
            feature_names: ["speed", "lag_1"],
            timezone_note: "timestamps as provided, timezone not verified",
          },
          limitations: ["Test set was reused across phases."],
          models: [
            {
              model_name: "xgboost_p5",
              model_type: "xgboost",
              model_version: "phase5-opt-v1",
              horizon_minutes: 15,
              horizon_steps: 3,
              status: "ready",
              artifact_sha256: "abcdef0123456789abcdef0123456789",
            },
          ],
        }),
        { status: 200 }
      )
    );

    render(
      <MemoryRouter>
        <ModelInformation />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("xgboost_p5")).toBeInTheDocument();
    });
    expect(screen.getByText("Test set was reused across phases.")).toBeInTheDocument();
    expect(screen.getByText(/not validated for other cities/i)).toBeInTheDocument();
  });
});
