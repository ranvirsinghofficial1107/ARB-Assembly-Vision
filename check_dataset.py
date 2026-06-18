from roboflow import Roboflow

API_KEY = "h4NaN2cmsgWZgk3ZxDLD"
rf = Roboflow(api_key=API_KEY)
project = rf.workspace().project("gearshift-assembly")

# Get project details
print(f"Project Name: {project.name}")
print(f"Total Images in Project: {project.images}")
