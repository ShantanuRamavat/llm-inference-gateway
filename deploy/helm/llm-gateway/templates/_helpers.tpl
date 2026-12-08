{{- define "gw.name" -}}{{ .Release.Name }}{{- end -}}

{{- define "gw.labels" -}}
app.kubernetes.io/part-of: llm-gateway
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end -}}

{{- define "gw.image" -}}{{ .Values.image.repository }}:{{ .Values.image.tag }}{{- end -}}
