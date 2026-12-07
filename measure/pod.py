import json
import os
import sys
import urllib.request
from pathlib import Path

def gql(query, variables=None):
    request = urllib.request.Request("https://api.runpod.io/graphql",
        data=json.dumps({"query":query, "variables":variables or {}}).encode(),
        headers={"Content-Type":"application/json", "Authorization":"Bearer "+os.environ["RUNPOD_API_KEY"]})
    with urllib.request.urlopen(request, timeout=25) as response:
        result=json.load(response)
    if "errors" in result:
        sys.exit([error["message"] for error in result["errors"]])
    return result["data"]

state = Path(__file__).with_name("rental-id")
cmd=sys.argv[1]
if cmd=="images":
    print([(p["name"],p["imageName"]) for p in gql("{ myself { pods { name imageName } } }")["myself"]["pods"]])
elif cmd=="create":
    assert not state.exists()
    pod=gql("mutation($input: PodFindAndDeployOnDemandInput!){podFindAndDeployOnDemand(input:$input){id name costPerHr}}",{"input":{
        "name":"mtg664-layer-measure", "imageName":sys.argv[2], "gpuTypeId":sys.argv[3],
        "gpuCount":1,"cloudType":"ALL","startSsh":True,"ports":"22/tcp","supportPublicIp":True,
        "containerDiskInGb":24,"volumeInGb":16,"volumeMountPath":"/workspace","minMemoryInGb":16,"minVcpuCount":4,
        "env":[{"key":"PUBLIC_KEY","value":Path.home().joinpath(".ssh/id_ed25519.pub").read_text().strip()}]
    }})["podFindAndDeployOnDemand"]
    state.write_text(pod["id"])
    print(pod)
elif cmd=="status":
    print(gql("query($id:String!){pod(input:{podId:$id}){id name desiredStatus runtime{ports{ip publicPort privatePort isIpPublic}}}}",{"id":state.read_text()}))
elif cmd=="end":
    print(gql("mutation($id:String!){podTerminate(input:{podId:$id})}",{"id":state.read_text()}))
