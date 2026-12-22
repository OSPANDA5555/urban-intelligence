import { z } from "zod";

export const SPEED_UNIT_LABEL = "speed units (unverified)";

export const ModelStatusItemSchema = z.object({
  model_name: z.string(),
  model_version: z.string(),
  status: z.string(),
});

export const HealthResponseSchema = z.object({
  status: z.string(),
  app_version: z.string(),
  available_horizons: z.array(z.number()),
  startup_rss_mb: z.number(),
  models: z.record(z.string(), ModelStatusItemSchema),
});

export const ReadyResponseSchema = z.object({
  status: z.string(),
  available_horizons: z.array(z.number()),
});

export const CongestionSchema = z.object({
  category: z.enum(["low", "moderate", "high", "severe"]).nullable(),
  reason: z.string().optional(),
  free_flow_ratio: z.number().optional(),
  reference_free_flow_speed: z.number().optional(),
  basis: z.string(),
  threshold_version: z.string(),
});

export const PredictionIntervalSchema = z.object({
  method: z.string(),
  nominal_level: z.string(),
  measured_validation_coverage: z.number(),
  lower: z.number(),
  upper: z.number(),
});

export const ForecastItemSchema = z.object({
  sensor_id: z.string(),
  horizon_minutes: z.number(),
  as_of: z.string(),
  forecast_timestamp: z.string(),
  timezone_note: z.string(),
  predicted_speed: z.number(),
  congestion: CongestionSchema,
  model_name: z.string(),
  model_version: z.string(),
  imputed_fraction: z.number(),
  warnings: z.array(z.string()),
  prediction_interval: PredictionIntervalSchema.optional(),
  actual_observed_speed: z.number().nullable().optional(),
});

export const ReplayResponseSchema = z.object({
  label: z.string(),
  split: z.string(),
  sensor_id: z.string(),
  as_of: z.string(),
  request_id: z.string(),
  input_window: z
    .object({
      timestamps: z.array(z.string()),
      speeds: z.array(z.number().nullable()),
    })
    .optional(),
  forecasts: z.array(ForecastItemSchema),
});

export const SensorsResponseSchema = z.object({
  count: z.number(),
  sensor_ids: z.array(z.string()),
});

export const ModelsResponseSchema = z.object({
  dataset: z.string(),
  dataset_license_status: z.string(),
  input_contract: z.object({
    window_length: z.number(),
    sampling_interval_minutes: z.number(),
    required_feature_count: z.number(),
    feature_names: z.array(z.string()),
    timezone_note: z.string(),
  }),
  limitations: z.array(z.string()),
  models: z.array(
    z.object({
      model_name: z.string(),
      model_type: z.string(),
      model_version: z.string(),
      horizon_minutes: z.number(),
      horizon_steps: z.number(),
      status: z.string(),
      artifact_sha256: z.string().nullable().optional(),
    })
  ),
});

export const ApiErrorBodySchema = z.object({
  code: z.string(),
  message: z.string(),
  request_id: z.string().optional(),
});

export type HealthResponse = z.infer<typeof HealthResponseSchema>;
export type ForecastItem = z.infer<typeof ForecastItemSchema>;
export type ReplayResponse = z.infer<typeof ReplayResponseSchema>;
export type SensorsResponse = z.infer<typeof SensorsResponseSchema>;
export type ModelsResponse = z.infer<typeof ModelsResponseSchema>;
export type CongestionInfo = z.infer<typeof CongestionSchema>;
