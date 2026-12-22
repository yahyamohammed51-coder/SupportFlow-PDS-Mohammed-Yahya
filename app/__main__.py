"""Run development server."""

import os
from app.app import create_app

if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 8501)), debug=False)
