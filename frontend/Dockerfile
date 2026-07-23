# Stage 1: Build the React client static assets
FROM node:20-alpine AS build

# Set working directory
WORKDIR /app

# Copy dependency files to optimize caching layers
COPY package*.json ./

# Install dependencies
RUN npm install

# Copy source assets
COPY . .

# Declare environment variables configuration arguments at build time
ARG VITE_API_URL
ENV VITE_API_URL=$VITE_API_URL

# Compile build distribution
RUN npm run build

# Stage 2: Serve compiled build via Nginx web server
FROM nginx:alpine

# Copy built distribution assets from Stage 1 into Nginx HTML folder
COPY --from=build /app/dist /usr/share/nginx/html

# Expose container HTTP port
EXPOSE 80

# Run Nginx in foreground
CMD ["nginx", "-g", "daemon off;"]
