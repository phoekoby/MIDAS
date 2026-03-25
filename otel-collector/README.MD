```bash
helm upgrade --install exporter-otel-collector ../charts/opentelemetry-collector -f ./exporter-values.yaml -n ae-monitoring
```
```bash
helm delete exporter-otel-collector -n ae-monitoring
```


```bash
kubectl apply -f cluster-rbac.yaml
```
```bash
helm upgrade --install exporter-metrics-otel-collector ../charts/opentelemetry-collector -f ./exporter-deployment-values.yaml -n ae-monitoring
```
```bash
helm delete exporter-metrics-otel-collector -n ae-monitoring
```


```bash
helm upgrade --install importer-otel-collector ../charts/opentelemetry-collector -f ./importer-values.yaml -n ae-monitoring
```
```bash
helm delete importer-otel-collector -n ae-monitoring
```
