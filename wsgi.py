"""
WSGI Entry Point.
Gunicorn imports this module and uses the `app` variable.
Can also be run directly for development: python wsgi.py
"""

from app.factory import create_app

app = create_app()

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
    )