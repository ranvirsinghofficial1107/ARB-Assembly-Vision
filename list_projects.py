from roboflow import Roboflow

API_KEY = "XPOfHKW6LjTBxHNuzMM0"
rf = Roboflow(api_key=API_KEY)

# Get the workspace details
workspace = rf.workspace()
print(f"Workspace Name: {workspace.name}")
print(f"Workspace ID/Url: {workspace.url}")

print("\nListing all projects in this workspace:")
projects = workspace.projects()
if not projects:
    print("No projects found! You need to create a project first.")
else:
    for p in projects:
        print(f" - Project Name: {p}")
