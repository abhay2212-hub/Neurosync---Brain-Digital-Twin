// Where the live NeuroSync backend runs.
//   ''                              -> same origin (when served by `uvicorn server.app:app`)
//   'https://your-app.onrender.com' -> a separately hosted backend (e.g. when the site is on Vercel)
// Leave it empty on Vercel to run the dashboard in demo mode (precomputed data, no live analysis).
window.NEUROSYNC_API = '';
