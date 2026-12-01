"""
wsgi.py
=======
WSGI entry point for production servers (Gunicorn, PythonAnywhere, etc.).
"""

from app import app as application

if __name__ == "__main__":
    application.run()
