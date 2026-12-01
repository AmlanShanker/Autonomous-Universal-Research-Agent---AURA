const FORWARDED_REQUEST_HEADERS = [
  "content-type",
  "idempotency-key",
  "traceparent",
  "x-request-id",
];

const FORWARDED_RESPONSE_HEADERS = [
  "cache-control",
  "content-type",
  "retry-after",
  "traceparent",
  "x-ratelimit-limit",
  "x-ratelimit-remaining",
  "x-ratelimit-reset-seconds",
  "x-request-id",
];

export default {
  async fetch(request) {
    const backendUrl = process.env.AURA_BACKEND_URL;
    const apiKey = process.env.AURA_BACKEND_API_KEY;

    if (!backendUrl || !apiKey) {
      return Response.json(
        { detail: "AURA API proxy is not configured." },
        { status: 503 },
      );
    }

    if (!["GET", "POST"].includes(request.method)) {
      return Response.json(
        { detail: "Method not allowed." },
        { status: 405, headers: { Allow: "GET, POST" } },
      );
    }

    let target;
    try {
      const base = new URL(backendUrl);
      if (base.protocol !== "https:" || base.pathname !== "/" || base.search || base.hash) {
        throw new Error("AURA_BACKEND_URL must be an HTTPS origin without a path.");
      }

      // client/vercel.json rewrites every /api/* request to this fixed function
      // and stores the original nested path in this private query parameter.
      const incoming = new URL(request.url);
      const routePath = incoming.searchParams.get("_aura_proxy_path");
      if (
        !routePath ||
        routePath.startsWith("/") ||
        routePath.split("/").some((segment) => segment === "." || segment === "..")
      ) {
        return Response.json(
          { detail: "AURA API proxy received an invalid route." },
          { status: 400 },
        );
      }

      const query = new URLSearchParams(incoming.searchParams);
      query.delete("_aura_proxy_path");
      const suffix = query.toString();
      target = new URL(`/${routePath}${suffix ? `?${suffix}` : ""}`, base);
    } catch {
      return Response.json(
        { detail: "AURA API proxy has an invalid backend URL or route configuration." },
        { status: 500 },
      );
    }

    const headers = new Headers();
    for (const name of FORWARDED_REQUEST_HEADERS) {
      const value = request.headers.get(name);
      if (value) headers.set(name, value);
    }
    // The service credential stays in the Vercel Function environment and is
    // never sent to the browser.
    headers.set("authorization", `Bearer ${apiKey}`);

    try {
      const upstream = await fetch(target, {
        method: request.method,
        headers,
        body: request.method === "POST" ? await request.arrayBuffer() : undefined,
        redirect: "manual",
      });

      const responseHeaders = new Headers();
      for (const name of FORWARDED_RESPONSE_HEADERS) {
        const value = upstream.headers.get(name);
        if (value) responseHeaders.set(name, value);
      }

      return new Response(upstream.body, {
        status: upstream.status,
        headers: responseHeaders,
      });
    } catch {
      return Response.json(
        { detail: "AURA backend is temporarily unavailable." },
        { status: 502 },
      );
    }
  },
};
