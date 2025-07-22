import json

def readJson(fileName):
    with open(fileName, "r") as f:
        return json.load(f)

def writeJson(fileName, data):
    with open(fileName, "w") as f:
        json.dump(data, f)