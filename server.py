from flask import Flask, render_template, redirect, url_for
import subprocess
import sys

app = Flask(__name__)

# Home page (frontend)
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/")
def style():
    return render_template("style.css")

@app.route("/")
def script():
    return render_template("script.js")

# Route to start OpenCV app
@app.route("/start")
def start_app():
    subprocess.Popen([sys.executable, "app.py"])
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True)
