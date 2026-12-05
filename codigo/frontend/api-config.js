// Vacio: la pagina llama a /api en su propio origen.
// Sirve en local (uvicorn) y en Vercel, porque vercel.json reenvia /api a Render.
// Solo llena esto si el front debe hablar directo con el API, sin ese reenvio:
// window.PICTO_API = "https://picto21-api.onrender.com";
window.PICTO_API = "";
