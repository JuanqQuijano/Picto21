# Guía de despliegue de Picto21

Picto21 se ejecuta como una aplicación web en Render. El servicio
despliega la API de FastAPI y sirve también la interfaz del juego. La
rama destinada al despliegue es `deploy`.

## Acceso al prototipo

El prototipo está disponible en: <https://picto21.onrender.com/>.

La API puede comprobarse en <https://picto21.onrender.com/api/salud>. La
primera solicitud puede tardar si el servicio estuvo inactivo.

## Ejecución local

**Requisitos:** Python 3.12 o compatible, Git y un navegador
actualizado.

1.  Clona el repositorio y entra al directorio `codigo`:

    ``` bash
    git clone https://github.com/JuanqQuijano/Picto21.git
    cd Picto21/codigo
    ```

2.  Opcionalmente, crea y activa un entorno virtual:

    ``` bash
    python -m venv .venv
    source .venv/bin/activate
    ```

    En Windows (PowerShell):

    ``` powershell
    .venv\Scripts\Activate.ps1
    ```

3.  Instala las dependencias e inicia el servidor:

    ``` bash
    pip install -r requirements.txt
    uvicorn backend.main:app --app-dir . --reload --port 8000
    ```

4.  Abre `http://127.0.0.1:8000` para utilizar Picto21. Comprueba el
    estado de la API en `http://127.0.0.1:8000/api/salud`.

Los archivos del modelo del orientador y la política aprendida están en
`codigo/ia_models/modelos/orientador.npz` y `datos/politica_q.json`.
Para regenerar los modelos desde `codigo/`, ejecuta:

``` bash
python ia_models/entrenar_hito2.py
python ia_models/entrenar_orientador.py
```

## Despliegue en Render

La configuración está definida en `render.yaml`, en la raíz del
repositorio.

  --------------------------------------------------------------------------------------------
  **Configuración**                   **Valor**
  ----------------------------------- --------------------------------------------------------
  Rama de despliegue                  `deploy`

  Servicio                            `picto21-api`

  Directorio raíz                     `codigo`

  Versión de Python                   `3.12.7`

  Comando de instalación              `pip install -r requirements.txt`

  Comando de inicio                   `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
  --------------------------------------------------------------------------------------------

### Pasos

1.  En Render, crea un **Blueprint** o un **Web Service** conectado al
    repositorio `JuanqQuijano/Picto21`.
2.  Selecciona la rama `deploy`. Si usas un Blueprint, Render obtiene la
    configuración desde `render.yaml`.
3.  Si configuras el Web Service manualmente, ingresa los valores
    indicados en la tabla.
4.  Inicia el despliegue y espera a que Render indique que el servicio
    está activo.
5.  Abre la URL pública asignada por Render. La interfaz del juego se
    encuentra en la ruta raíz (`/`).
6.  Verifica la API visitando `https://TU-URL-DE-RENDER/api/salud`. La
    respuesta debe incluir `"ok": true`.

Con el despliegue automático habilitado, los cambios enviados a la rama
`deploy` vuelven a publicar la aplicación.

## Rutas principales de la API

  -----------------------------------------------------------------------
  **Método**              **Ruta**                **Función**
  ----------------------- ----------------------- -----------------------
  `GET`                   `/api/salud`            Comprueba que la API
                                                  está activa e informa
                                                  el estado de los
                                                  modelos y el catálogo.

  `POST`                  `/api/validar`          Valida la respuesta
                                                  escrita para una carta.

  `POST`                  `/api/sugerir`          Recomienda pedir, parar
                                                  o usar una mejora.

  `POST`                  `/api/orientar`         Proporciona pistas o
                                                  ayuda según el estado
                                                  del juego.
  -----------------------------------------------------------------------

## Solución de problemas

-   **El servicio no inicia:** revisa los registros de Render y confirma
    que el directorio raíz sea `codigo`.
-   **La API no responde:** prueba `/api/salud` y revisa los registros
    del servicio.
-   **La primera respuesta tarda:** el servicio gratuito puede entrar en
    reposo cuando no recibe solicitudes.
-   **El dictado por micrófono no funciona:** usa Chrome o Edge, permite
    el acceso al micrófono y abre el sitio de producción mediante HTTPS.
