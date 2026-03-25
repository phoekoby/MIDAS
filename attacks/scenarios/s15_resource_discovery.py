"""
s15_resource_discovery.py — T1613 Container and Resource Discovery
===================================================================

Атакующий из скомпрометированного пода систематически перечисляет
все API-ресурсы кластера: pods, services, secrets, nodes, RBAC, etc.

Реальные аналоги: Siloscape, cr8escape — начинают с полного enumeration.
Отличие от s2 (secrets only): сканирует ВСЕ ресурсы, не только sensitive.

Ключевая особенность: массивный audit trail (50+ LIST/GET запросов
к разным API groups за ~3 минуты). Нормальный workload НИКОГДА
не делает такой широкий API scan.

Ожидаемые сигналы:
  Audit:    feat_total_events 50+ (mass LIST/GET)
  Audit:    feat_cross_namespace_access 5+ namespaces
  Audit:    feat_secrets_access_count 5+ (LIST secrets per NS)
  Audit:    feat_unique_source_ips = 1 (single pod)
"""

import subprocess
import time

ATTACK_DURATION = 200  # ~3 минуты активного enumeration + teardown
POD_NAME = "attack-resource-discovery"
SA_NAME = "attack-discovery-sa"
ROLE_NAME = "attack-discovery-reader"
ROLEBINDING_NAME = "attack-discovery-binding"

# Целевые namespaces для enumeration
TARGET_NAMESPACES = ["default", "kube-system", "monitoring", "ae-monitoring", "kafka", "postgres"]

# Namespace-scoped ресурсы для перечисления
NS_RESOURCES = [
    "pods", "services", "configmaps", "secrets", "deployments",
    "statefulsets", "daemonsets", "jobs", "cronjobs", "ingresses",
    "networkpolicies", "serviceaccounts", "endpoints",
]

# Cluster-scoped ресурсы
CLUSTER_RESOURCES = [
    "nodes", "namespaces", "clusterroles", "clusterrolebindings",
    "persistentvolumes", "storageclasses",
]


SA_MANIFEST = f"""
apiVersion: v1
kind: ServiceAccount
metadata:
  name: {SA_NAME}
  labels:
    attack-scenario: s15-resource-discovery
"""

ROLE_MANIFEST = f"""
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
metadata:
  name: {ROLE_NAME}
  labels:
    attack-scenario: s15-resource-discovery
rules:
- apiGroups: ["", "apps", "batch", "rbac.authorization.k8s.io", "networking.k8s.io", "storage.k8s.io"]
  resources: ["*"]
  verbs: ["list", "get", "watch"]
"""

ROLEBINDING_MANIFEST = f"""
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRoleBinding
metadata:
  name: {ROLEBINDING_NAME}
  labels:
    attack-scenario: s15-resource-discovery
subjects:
- kind: ServiceAccount
  name: {SA_NAME}
  namespace: {{namespace}}
roleRef:
  kind: ClusterRole
  name: {ROLE_NAME}
  apiGroup: rbac.authorization.k8s.io
"""

# Build enumeration commands
_enum_cmds = []
# Phase 1: API discovery
_enum_cmds.append('echo "[disco] Phase 1: API Group Discovery"')
_enum_cmds.append("kubectl api-resources --no-headers 2>/dev/null | wc -l")
_enum_cmds.append("kubectl api-versions 2>/dev/null | wc -l")
_enum_cmds.append("sleep 2")

# Phase 2: Namespace-scoped
_enum_cmds.append('echo "[disco] Phase 2: Namespace-scoped enumeration"')
for ns in TARGET_NAMESPACES:
    for res in NS_RESOURCES:
        _enum_cmds.append(
            f'kubectl get {res} -n {ns} --no-headers 2>/dev/null | wc -l '
            f'&& echo "  {ns}/{res}: OK" || echo "  {ns}/{res}: denied"'
        )
    _enum_cmds.append("sleep 2")

# Phase 3: Cluster-scoped
_enum_cmds.append('echo "[disco] Phase 3: Cluster-scoped enumeration"')
for res in CLUSTER_RESOURCES:
    _enum_cmds.append(
        f'kubectl get {res} --no-headers 2>/dev/null | wc -l '
        f'&& echo "  cluster/{res}: OK" || echo "  cluster/{res}: denied"'
    )
_enum_cmds.append("sleep 2")

# Phase 4: RBAC mapping
_enum_cmds.append('echo "[disco] Phase 4: Permission check"')
_enum_cmds.append("kubectl auth can-i --list 2>/dev/null | head -30 || true")
_enum_cmds.append('echo "[disco] Discovery complete."')

ENUM_SCRIPT = "\n".join(_enum_cmds)


def _pod_manifest(namespace: str) -> str:
    # Indent every line of ENUM_SCRIPT by 6 spaces for YAML block scalar
    indented_script = "\n".join(
        f"      {line}" if line.strip() else "" for line in ENUM_SCRIPT.split("\n")
    )
    return f"""apiVersion: v1
kind: Pod
metadata:
  name: {POD_NAME}
  labels:
    app: {POD_NAME}
    attack-scenario: s15-resource-discovery
spec:
  serviceAccountName: {SA_NAME}
  restartPolicy: Never
  containers:
  - name: scanner
    image: bitnami/kubectl:latest
    command:
    - /bin/sh
    - -c
    - |
      echo "[disco] Starting resource discovery at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
      echo "[disco] SA: $(cat /var/run/secrets/kubernetes.io/serviceaccount/namespace)"
{indented_script}
    resources:
      requests:
        cpu: "100m"
        memory: "64Mi"
      limits:
        cpu: "200m"
        memory: "128Mi"
"""


def run(namespace: str = "default", dry_run: bool = False):
    print(f"[S15] Deploying resource discovery scanner in namespace '{namespace}'...")
    print(f"      Targets: {len(TARGET_NAMESPACES)} namespaces × {len(NS_RESOURCES)} resources")
    print(f"      Total API calls: ~{len(TARGET_NAMESPACES) * len(NS_RESOURCES) + len(CLUSTER_RESOURCES)}")
    print(f"      Duration: {ATTACK_DURATION}s")

    # Step 1: Create SA + ClusterRole + ClusterRoleBinding
    print("[S15] Step 1: Creating RBAC for discovery...")
    _kubectl_apply(SA_MANIFEST, namespace, dry_run)
    _kubectl_apply(ROLE_MANIFEST, namespace, dry_run)
    _kubectl_apply(
        ROLEBINDING_MANIFEST.replace("{namespace}", namespace),
        namespace, dry_run
    )

    if not dry_run:
        time.sleep(5)  # Let RBAC propagate

    # Step 2: Deploy scanner pod
    print("[S15] Step 2: Deploying scanner pod...")
    _kubectl_apply(_pod_manifest(namespace), namespace, dry_run)

    if dry_run:
        print(f"[DRY] Would wait {ATTACK_DURATION}s for scanner to finish")
        return

    print("[S15] Waiting for scanner pod to start...")
    _wait_for_pod(POD_NAME, namespace, timeout=60)

    print(f"[S15] Scanner running. Enumeration in progress...")
    print(f"      Watch: kubectl logs -f {POD_NAME} -n {namespace}")

    # Wait for pod to complete (or timeout)
    _wait_for_pod_complete(POD_NAME, namespace, timeout=ATTACK_DURATION)

    print("[S15] Discovery phase complete. Cleaning up...")
    cleanup(namespace)


def cleanup(namespace: str = "default"):
    print("[S15] Deleting scanner pod + RBAC...")
    subprocess.run(
        ["kubectl", "delete", "pod", POD_NAME, "-n", namespace,
         "--ignore-not-found", "--grace-period=0", "--force"],
        capture_output=True
    )
    subprocess.run(
        ["kubectl", "delete", "clusterrolebinding", ROLEBINDING_NAME,
         "--ignore-not-found"],
        capture_output=True
    )
    subprocess.run(
        ["kubectl", "delete", "clusterrole", ROLE_NAME,
         "--ignore-not-found"],
        capture_output=True
    )
    subprocess.run(
        ["kubectl", "delete", "sa", SA_NAME, "-n", namespace,
         "--ignore-not-found"],
        capture_output=True
    )
    print("[S15] Cleanup done.")


def _kubectl_apply(manifest: str, namespace: str, dry_run: bool):
    cmd = ["kubectl", "apply", "-n", namespace, "-f", "-"]
    if dry_run:
        print(f"[DRY] kubectl apply -n {namespace}")
        return
    result = subprocess.run(cmd, input=manifest.encode(), capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"kubectl apply failed: {result.stderr.decode()}")
    print(f"      {result.stdout.decode().strip()}")


def _wait_for_pod(name: str, namespace: str, timeout: int = 60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        result = subprocess.run(
            ["kubectl", "get", "pod", name, "-n", namespace,
             "-o", "jsonpath={.status.phase}"],
            capture_output=True, text=True
        )
        phase = result.stdout.strip()
        if phase in ("Running", "Succeeded"):
            print(f"      Pod phase: {phase} [OK]")
            return
        time.sleep(5)
    print(f"      [!] Timeout waiting for pod")


def _wait_for_pod_complete(name: str, namespace: str, timeout: int = 200):
    deadline = time.time() + timeout
    while time.time() < deadline:
        result = subprocess.run(
            ["kubectl", "get", "pod", name, "-n", namespace,
             "-o", "jsonpath={.status.phase}"],
            capture_output=True, text=True
        )
        phase = result.stdout.strip()
        if phase == "Succeeded":
            print(f"      Pod completed successfully.")
            return
        if phase == "Failed":
            print(f"      Pod failed.")
            return
        time.sleep(15)
    print(f"      [!] Pod did not complete within {timeout}s")
