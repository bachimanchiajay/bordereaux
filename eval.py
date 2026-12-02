# Task: Deploy and Test My Three-Service Teams AI Application on Docker Desktop Kubernetes

Act as a Senior DevOps Engineer, Kubernetes Architect, Python Backend Engineer, and Microsoft Teams Bot Framework specialist.

I have an existing application consisting of three independent services:

1. Teams Bot Service – Main orchestrator.
2. Backend Service 1 – Called by the Teams orchestrator.
3. Backend Service 2 – Called by the Teams orchestrator.

The Teams Bot Service is the entry point. It receives incoming Teams messages through `/api/messages`, processes them, invokes the appropriate backend services, collects their responses, and sends the final response back to Teams.

My development environment:
- MacBook Pro with macOS.
- Docker Desktop installed.
- Docker Desktop Kubernetes cluster already created.
- Existing source code for all three services.
- Local testing through Microsoft 365 Agents Playground is supported.
- Production deployment will eventually happen in a separate enterprise Kubernetes environment.

## PRIMARY OBJECTIVE

Deploy all three existing services into Docker Desktop Kubernetes and make the complete application work end to end.

Do not simply generate YAML files. Implement, deploy, execute, validate, troubleshoot, and test the application.

## PHASE 1: Inspect Existing Application

Before making any changes:

1. Inspect the complete repository structure.
2. Identify all three services and their entry points.
3. Identify their existing ports.
4. Identify all API endpoints.
5. Identify how the Teams Bot communicates with Backend Service 1 and Backend Service 2.
6. Identify environment variables and dependencies.
7. Identify Bot Framework adapter and authentication implementation.
8. Identify existing health-check endpoints.
9. Identify database, cache, storage, or other dependencies.
10. Identify existing Dockerfiles and deployment configurations.

Create an architecture document showing:

- Teams Bot Service.
- Backend Service 1.
- Backend Service 2.
- Request and response flow.
- Internal API communication.
- External messaging endpoint.
- Ports and protocols.
- Configuration dependencies.

Do not assume port numbers or API paths. Discover them from the source code.

Do not modify business logic unnecessarily.

## PHASE 2: Dockerize All Three Services

Create or update Dockerfiles for all three services.

Requirements:

- Use production-appropriate Python base images compatible with the application.
- Install dependencies correctly.
- Use non-root users where possible.
- Configure application startup commands.
- Configure container logging to stdout/stderr.
- Avoid copying unnecessary files.
- Include appropriate .dockerignore files.
- Do not include secrets inside images.
- Ensure containers shut down gracefully.

Build all three images locally.

Use consistent image names and a local development tag.

Verify that each container starts independently.

## PHASE 3: Kubernetes Deployment

Use the existing Docker Desktop Kubernetes cluster.

Create a dedicated namespace:

teams-ai-local

Create Kubernetes manifests for:

1. Namespace.
2. Teams Bot Deployment.
3. Teams Bot Service.
4. Backend Service 1 Deployment.
5. Backend Service 1 Service.
6. Backend Service 2 Deployment.
7. Backend Service 2 Service.
8. ConfigMap.
9. Kubernetes Secrets.
10. Readiness probes.
11. Liveness probes.
12. Resource requests and limits.
13. Ingress configuration, if required.

Use ClusterIP services for internal backend communication.

Configure Kubernetes DNS:

- Teams service: teams-service
- Backend 1: backend1-service
- Backend 2: backend2-service

The Teams orchestrator must call backend services using Kubernetes internal DNS.

For example:

http://backend1-service:<actual-port>/<actual-api-path>

http://backend2-service:<actual-port>/<actual-api-path>

Never use localhost to communicate between Kubernetes pods.

Do not hardcode credentials or tokens in YAML files.

Use environment variables and Kubernetes Secrets.

Ensure all three services can communicate within the same namespace.

## PHASE 4: Configure Teams Messaging Endpoint

The Teams Bot Service must expose its existing messaging endpoint:

POST /api/messages

Requirements:

1. Preserve the existing Bot Framework implementation.
2. Preserve Microsoft App ID and tenant configuration.
3. Preserve existing authentication and token validation.
4. Do not replace the existing bot adapter with a dummy FastAPI endpoint.
5. Ensure the endpoint is reachable through the Kubernetes Service.
6. Ensure the service supports the required Bot Framework request and response lifecycle.
7. Configure the appropriate port and targetPort.
8. Verify the endpoint locally.

Expose the endpoint through Kubernetes port-forwarding.

Example:

kubectl port-forward service/teams-service 3978:3978 -n teams-ai-local

Expected local endpoint:

http://localhost:3978/api/messages

Use the actual configured port if it differs from 3978.

IMPORTANT:

Port-forwarding provides local access only. It does not make the endpoint publicly accessible to Microsoft's cloud-hosted Teams service.

For real Microsoft Teams integration, prepare a secure HTTPS ingress configuration with TLS and a publicly reachable endpoint approved for development use.

Do not use ngrok or other tunnelling solutions.

## PHASE 5: Configure Backend Communication

Update the Teams orchestrator configuration to use Kubernetes internal service URLs.

Verify:

1. Teams service can resolve Backend 1 DNS.
2. Teams service can resolve Backend 2 DNS.
3. Backend 1 health endpoint responds.
4. Backend 2 health endpoint responds.
5. Backend APIs return expected responses.
6. Timeout and exception handling work correctly.
7. The orchestrator can handle backend failures gracefully.

Do not change existing business workflows.

Do not introduce mock responses into production application code.

## PHASE 6: Deploy to Docker Desktop Kubernetes

Perform the following steps:

1. Verify Docker Desktop is running.
2. Verify Kubernetes is running.
3. Verify kubectl context is docker-desktop.
4. Build all three Docker images.
5. Make the locally built images available to Docker Desktop Kubernetes.
6. Apply Kubernetes manifests.
7. Wait for deployments to become ready.
8. Verify pods and services.
9. Verify container startup logs.
10. Verify internal DNS resolution.
11. Verify backend API connectivity.

Use imagePullPolicy: IfNotPresent for locally built development images.

Do not assume deployment succeeded just because kubectl apply returns successfully.

Check actual pod readiness.

## PHASE 7: End-to-End Testing

Create and execute an end-to-end test suite.

Test cases:

TEST 1: Teams service health check.

TEST 2: Backend Service 1 health check.

TEST 3: Backend Service 2 health check.

TEST 4: Teams orchestrator calling Backend 1.

TEST 5: Teams orchestrator calling Backend 2.

TEST 6: Teams orchestrator calling both services in the expected business workflow.

TEST 7: Incoming POST request to /api/messages using a valid Bot Framework activity and authentication context.

TEST 8: Verify the incoming message is processed through the existing orchestrator.

TEST 9: Verify the expected backend services are invoked.

TEST 10: Verify the final response is returned through the Bot Framework adapter.

TEST 11: Simulate Backend 1 being unavailable.

TEST 12: Simulate Backend 2 being unavailable.

TEST 13: Verify timeout, error handling and recovery.

TEST 14: Restart the Teams Bot pod and verify recovery.

TEST 15: Restart backend pods and verify recovery.

IMPORTANT:
Do not treat a basic HTTP 200 response from /api/messages as proof of a successful Teams conversation.

Use a valid Bot Framework activity and authentication flow. Where a real Teams conversation reference is required, test using the existing Microsoft 365 Agents Playground integration.

Do not fabricate a successful end-to-end result if the real Teams channel is not connected.

## PHASE 8: Logging and Monitoring

Configure and validate:

- Container logs.
- Kubernetes pod logs.
- Request correlation IDs.
- Service-to-service request logs.
- Error logs.
- Health endpoints.
- Deployment status.
- Pod restart information.

Provide commands to monitor the entire application.

## PHASE 9: Production Readiness

Prepare the local deployment so it can be adapted to enterprise Kubernetes.

Requirements:

- Separate development and production configuration.
- No hardcoded localhost URLs.
- No secrets in Git.
- Configurable container image tags.
- Configurable resource limits.
- Readiness and liveness probes.
- Graceful shutdown.
- Secure service-to-service communication where required.
- TLS ingress configuration.
- Production deployment considerations.
- Avoid Docker Desktop-specific assumptions in application code.

Do not deploy anything to production.

## PHASE 10: Final Deliverables

Create the following artifacts:

1. Dockerfiles for all three services.
2. Docker build configuration if appropriate.
3. Kubernetes YAML manifests.
4. ConfigMap and Secrets template.
5. Deployment and cleanup scripts.
6. End-to-end test scripts.
7. Architecture diagram using Mermaid.
8. Deployment README.
9. Troubleshooting guide.
10. Production migration checklist.

Include these commands in the README:

- Build all images.
- Deploy all services.
- Check pod status.
- Check service status.
- View logs.
- Port-forward the Teams service.
- Test health endpoints.
- Run end-to-end tests.
- Restart deployments.
- Delete local deployment.

## EXECUTION RULES

1. Inspect the source code before modifying anything.
2. Work with the actual existing three services.
3. Do not create duplicate services.
4. Do not remove existing application functionality.
5. Do not replace real integrations with mocks.
6. Do not invent API endpoints or ports.
7. Do not overwrite existing environment configurations without reviewing them.
8. Do not expose secrets in logs or reports.
9. Make changes incrementally.
10. Execute commands and validate the results.
11. Fix deployment errors before proceeding.
12. If something requires external Microsoft Teams access, clearly identify the limitation.
13. Never claim that a test passed without actually executing it.
14. Preserve the existing local development workflow.

## FINAL REPORT

At the end, provide:

- Architecture implemented.
- Files created or modified.
- Docker image build results.
- Kubernetes deployment status.
- Pod readiness status.
- Internal DNS connectivity results.
- Backend integration test results.
- /api/messages endpoint test results.
- Teams Playground integration status.
- Remaining issues.
- Production deployment recommendations.

Start by inspecting the repository. Then proceed phase by phase. Do not stop after generating configuration files. Your goal is a functioning local Kubernetes deployment with verified end-to-end integration wherever the available testing environment permits.
