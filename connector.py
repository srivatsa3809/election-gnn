import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

import truststore
truststore.inject_into_ssl()



load_dotenv()  # reads your .env file

print("User:", repr(os.getenv("NEO4J_USERNAME")))
print("Pass length:", len(os.getenv("NEO4J_PASSWORD") or ""))

URI = os.getenv("NEO4J_URI")
AUTH = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))

with GraphDatabase.driver(URI, auth=AUTH) as driver:
    driver.verify_connectivity()
    print("Connected to Neo4j Aura successfully!")