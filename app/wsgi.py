"""Production WSGI entrypoint for Gunicorn."""

from app.app import create_app

application = create_app()
