


```
openssl req -x509 -newkey rsa:2048 \
  -keyout key.pem \
  -out cert.pem \
  -days 365 \
  -nodes \
  -subj "/CN=localhost"


uvicorn main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --ssl-keyfile=key.pem \
    --ssl-certfile=cert.pem
```
