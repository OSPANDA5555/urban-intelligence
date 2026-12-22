import { z } from "zod";
import { CongestionSchema } from "./schemas";

export const TrafficBannerSchema = z.object({
  mode: z.string(),
  mode_label: z.string(),
  source: z.string(),
  unit: z.string(),
  source_timezone: z.string(),
  compatibility_status: z.string(),
  forecasts_enabled: z.boolean(),
  compatibility_reason: z.string(),
});

export const TrafficStatusSchema = TrafficBannerSchema.extend({
  cursor_index: z.number(),
  latest_observation_utc: z.string().nullable(),
  virtual_clock_utc: z.string().nullable(),
  freshness_status: z.string(),
  freshness_age_minutes: z.number().nullable(),
  sensor_count: z.number(),
  latest_run: z
    .object({
      id: z.number(),
      status: z.string(),
      started_at_utc: z.string(),
      finished_at_utc: z.string().nullable(),
      records_stored: z.number(),
      forecasts_created: z.number(),
      error_message: z.string().nullable(),
    })
    .nullable(),
});

export const TrafficObservationSchema = z.object({
  segment_id: z.string(),
  timestamp_utc: z.string(),
  local_timestamp: z.string(),
  source_timezone: z.string(),
  speed: z.number().nullable(),
  observed: z.union([z.number(), z.boolean()]),
  quality_status: z.string(),
  latitude: z.number().nullable().optional(),
  longitude: z.number().nullable().optional(),
  congestion: CongestionSchema,
});

export const TrafficLatestResponseSchema = TrafficBannerSchema.extend({
  count: z.number(),
  observations: z.array(TrafficObservationSchema),
});

export const TrafficCongestionResponseSchema = TrafficBannerSchema.extend({
  timestamp_utc: z.string().nullable(),
  basis: z.string(),
  threshold_version: z.string(),
  total_sensors: z.number(),
  counts: z.object({
    low: z.number(),
    moderate: z.number(),
    high: z.number(),
    severe: z.number(),
    unavailable: z.number(),
  }),
});

export const TrafficVerificationResponseSchema = TrafficBannerSchema.extend({
  total_verified_pairs: z.number(),
  observed_targets_only: z.boolean(),
  by_horizon: z.array(
    z.object({
      horizon_minutes: z.number(),
      n_verified: z.number(),
      mae: z.number(),
      rmse: z.number(),
      mean_bias: z.number(),
    })
  ),
});

export const TrafficAnomalySchema = z.object({
  id: z.number(),
  sensor_id: z.string(),
  anomaly_type: z.string(),
  severity: z.string(),
  message: z.string(),
  start_utc: z.string(),
  end_utc: z.string(),
  observed_speed: z.number().nullable(),
  baseline_speed: z.number().nullable(),
  score: z.number().nullable(),
  supporting: z.record(z.string(), z.unknown()),
});

export const TrafficAnomaliesResponseSchema = TrafficBannerSchema.extend({
  count: z.number(),
  anomalies: z.array(TrafficAnomalySchema),
});

export const TrafficPatternsResponseSchema = TrafficBannerSchema.extend({
  split: z.string(),
  observation_period: z.string(),
  year: z.number(),
  missing_data_treatment: z.string(),
  n_observed_readings: z.number(),
  n_missing_excluded: z.number(),
  weekday_mean_speed: z.number(),
  weekend_mean_speed: z.number(),
  am_trough: z.object({ hour: z.number(), mean_speed: z.number() }),
  pm_trough: z.object({ hour: z.number(), mean_speed: z.number() }),
  hourly_profile: z.array(
    z.object({
      hour: z.number(),
      label: z.string(),
      weekday_mean: z.number().nullable(),
      weekend_mean: z.number().nullable(),
    })
  ),
  recurrently_congested_sensors: z.array(
    z.object({ sensor_id: z.string(), mean_speed: z.number() })
  ),
  insights: z.array(z.string()),
});

export type TrafficStatus = z.infer<typeof TrafficStatusSchema>;
export type TrafficObservation = z.infer<typeof TrafficObservationSchema>;
export type TrafficCongestionResponse = z.infer<typeof TrafficCongestionResponseSchema>;
export type TrafficVerificationResponse = z.infer<typeof TrafficVerificationResponseSchema>;
export type TrafficAnomaly = z.infer<typeof TrafficAnomalySchema>;
export type TrafficPatternsResponse = z.infer<typeof TrafficPatternsResponseSchema>;
