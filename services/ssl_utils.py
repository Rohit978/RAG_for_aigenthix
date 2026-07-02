# ssl config for outbound requests
import ssl
import certifi

# shared verified context to avoid recreating connections
ssl_context: ssl.SSLContext = ssl.create_default_context(cafile=certifi.where())

