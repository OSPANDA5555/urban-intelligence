import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiClientError, fetchReady, fetchReplay, fetchSensors } from "../src/services/api";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("API service", () => {
  it("maps Phase 6 error responses including request_id", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          code: "sensor_not_found",
          message: "Unknown sensor ID",
          request_id: "err-42",
        }),
        { status: 404, headers: { "Content-Type": "application/json" } }
      )
    );

    await expect(fetchSensors()).rejects.toMatchObject({
      name: "ApiClientError",
      status: 404,
      code: "sensor_not_found",
      message: "Unknown sensor ID",
      requestId: "err-42",
    });
  });

  it("fails visibly with schema_mismatch when backend returns unexpected JSON", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ unexpected: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    let caught: unknown;
    try {
      await fetchSensors();
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(ApiClientError);
    expect((caught as ApiClientError).code).toBe("schema_mismatch");
  });

  it("treats HTTP 503 on /ready as not ready without throwing", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ code: "not_ready", message: "models loading" }), {
        status: 503,
        headers: { "Content-Type": "application/json" },
      })
    );

    const res = await fetchReady();
    expect(res).toEqual({ ready: false, horizons: [] });
  });

  it("passes sensor_id and val_index query params to /api/v1/replay", async () => {
    const spy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          label: "historical replay, not live",
          split: "val",
          sensor_id: "773869",
          as_of: "2012-05-20 08:20:00",
          request_id: "ok-1",
          forecasts: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    );

    await fetchReplay("773869", 100);
    expect(spy).toHaveBeenCalledWith(
      "/api/v1/replay?sensor_id=773869&val_index=100",
      expect.objectContaining({ method: "GET" })
    );
  });
});
