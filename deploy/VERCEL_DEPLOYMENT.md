# Deploy AURA with Vercel

AURA can use Vercel for its React/Vite frontend and FastAPI HTTP API. The durable research worker must run as a separate background service because it continuously polls MongoDB for queued jobs; it is not a normal request-scoped Vercel Function.

## Deployment layout

| Component | Host | Project root / command |
|---|---|---|
| React + Vite frontend | Vercel | Root Directory: `client` |
| FastAPI API | Vercel | Repository root; Vercel detects `api/app.py` |
| Research worker | Render Background Worker (or another always-on worker host) | Dockerfile: `./Dockerfile`; command: `python -m workers.research_worker` |
| Database | MongoDB Atlas | Persistent database shared by API and worker |

The root `vercel.json` gives the FastAPI function up to 60 seconds. The `client/vercel.json` gives the authenticated frontend proxy up to 60 seconds. These settings fit Vercel Hobby's documented maximum; check the current limits for your plan before increasing them.

## 1. Deploy the FastAPI backend to Vercel

1. Open [Vercel New Project](https://vercel.com/new) and import this GitHub repository.
2. Create a project named something like `aura-api`.
3. Leave **Root Directory** set to the repository root (do not select `client`).
4. Let Vercel detect FastAPI/Python. Do not add a custom build command or output directory.
5. Add the backend environment variables below before deploying.

Required backend environment variables:

- `AURA_DATABASE_BACKEND=mongodb`
- `AURA_DATABASE_URI` — MongoDB connection URI (sensitive)
- `MONGODB_DATABASE=aura` (or your chosen database name)
- `LLM_PROVIDER=groq`
- `GROQ_API_KEY` — provider key (sensitive)
- `AURA_API_AUTH_ENABLED=true`
- `AURA_API_KEYS` — JSON array containing a strong random service key, for example the shape `[{"id":"vercel-frontend","key":"GENERATE_A_RANDOM_SECRET_AT_LEAST_32_CHARACTERS","role":"operator","tenant_id":"public-demo"}]`

Generate the service key locally; use the exact same key in the frontend project's `AURA_BACKEND_API_KEY` variable. Do not put it in a `VITE_*` variable, source code, GitHub, or a browser. The `operator` role is needed because the UI creates research runs and enqueues jobs. Use a dedicated least-privilege MongoDB database user, not an Atlas administrator.

Optional backend settings:

- `AURA_API_RATE_LIMIT=120`
- `AURA_API_RATE_WINDOW_SECONDS=60`
- `AURA_CORS_ORIGINS=https://YOUR-FRONTEND.vercel.app`

Deploy and copy the backend's HTTPS deployment origin. Check `https://YOUR-BACKEND.vercel.app/health`; it should return a JSON status of `ok`.

## 2. Deploy the frontend to Vercel

1. Import the same GitHub repository again as a **separate Vercel project**, for example `aura-web`.
2. Set **Root Directory** to `client`.
3. Framework Preset: Vite. Build Command: `npm run build`. Output Directory: `dist`.
4. Add these environment variables:

- `VITE_AURA_API_URL=/api` — public relative path used by the browser.
- `AURA_BACKEND_URL=https://YOUR-BACKEND.vercel.app` — backend origin, without a path.
- `AURA_BACKEND_API_KEY` — the same secret configured in the backend's `AURA_API_KEYS`; mark it sensitive.

The `client/api/[...path].js` Vercel Function forwards browser API requests to FastAPI and adds the bearer key server-side. The key is not exposed in the Vite bundle. The browser calls the same-origin `/api/*` route, avoiding direct browser-to-backend CORS requests.

Deploy the frontend. Open the deployed site and confirm the API health indicator is online.

## 3. Run the persistent research worker

Vercel Functions are request-driven and should not be used as a permanently running queue-polling process. Create a **Background Worker** on Render (or an equivalent always-on worker host):

1. Connect the same GitHub repository.
2. Choose the Docker environment and repository-root Dockerfile `./Dockerfile`.
3. Set the start command to `python -m workers.research_worker`.
4. Configure the same database and LLM environment variables used by the API:
   - `AURA_DATABASE_BACKEND=mongodb`
   - `AURA_DATABASE_URI`
   - `MONGODB_DATABASE`
   - `LLM_PROVIDER=groq`
   - `GROQ_API_KEY`
   - Any configured fallback-provider variables.
5. Deploy and confirm the worker stays running.

The API and worker must use the same MongoDB cluster, database name, and collection data. Do not run the worker with the in-memory database backend.

## 4. Verify an end-to-end research run

1. Open the public frontend.
2. Confirm the API health indicator is online.
3. Create a small research run.
4. Confirm it appears in Research Runs.
5. Enqueue it from Agent Pipeline.
6. Confirm the background worker claims the job and task progress advances.
7. Check Reports & Insights, Evidence Explorer, and Execution Observability after completion.

## Important public-demo security notes

- The frontend proxy uses one server-side operator credential. Without end-user login, all visitors share the configured `public-demo` tenant and can see or change that tenant's research data. Use a dedicated demo database with no private data.
- Anyone can submit work through a public demo. Apply provider spending limits and platform-level abuse protection before sharing the URL widely. The API's in-process rate limiter is not a global distributed quota across serverless instances.
- Never disable API authentication on a public deployment. Never expose the service key through `VITE_*` variables.
- Configure MongoDB network access for the API and worker hosts. Prefer fixed/known egress where available; if broad network access is unavoidable, use a dedicated least-privilege database user and a strong password.
- Vercel Functions have plan-specific execution, memory, and bundle limits. A long-running research task belongs in the persistent worker, not inside an HTTP request.
- Vercel environment-variable changes apply to new deployments; redeploy after changing them.
