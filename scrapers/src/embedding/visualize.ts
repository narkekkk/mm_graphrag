import fs from 'fs';
import path from 'path';
import { UMAP } from 'umap-js';

import { ClusterResult } from '../types/Embedding';
import { AppLogger, buildLogger } from '../utils/logger';

const logger: AppLogger = buildLogger('visualize');

interface VisualizationPoint {
  x: number;
  y: number;
  adId: string;
  adHash: string;
  description: string;
  clusterId: number;
  clusterLabel: string;
  videoPath: string;
}

// Color palette for clusters (colorblind-friendly)
const CLUSTER_COLORS = [
  '#e41a1c', // red
  '#377eb8', // blue  
  '#4daf4a', // green
  '#984ea3', // purple
  '#ff7f00', // orange
  '#ffff33', // yellow
  '#a65628', // brown
  '#f781bf', // pink
  '#999999', // gray
  '#66c2a5', // teal
  '#fc8d62', // salmon
  '#8da0cb', // lavender
];

const NOISE_COLOR = '#cccccc';

export async function generateVisualization(
  clusterResultPath: string,
  embeddingCachePath: string,
  outputPath: string,
  creativesDir: string = 'output/creatives'
): Promise<void> {
  logger.info({ clusterResultPath, embeddingCachePath, creativesDir }, 'Loading data for visualization');

  // Load cluster results
  const clusterResult: ClusterResult = JSON.parse(fs.readFileSync(clusterResultPath, 'utf8'));
  
  // Load embeddings cache to get full vectors
  const embeddingCache = JSON.parse(fs.readFileSync(embeddingCachePath, 'utf8'));
  const embeddings = embeddingCache.embeddings as Record<string, { embedding: number[]; description: string; adId: string }>;

  // Build data for UMAP
  const adHashes = Object.keys(clusterResult.embeddings);
  const vectors: number[][] = [];
  const metadata: Array<{ adHash: string; adId: string; description: string; clusterId: number; videoPath: string }> = [];

  // Get absolute path for creatives
  const absoluteCreativesDir = path.resolve(creativesDir);

  for (const adHash of adHashes) {
    const embeddingData = embeddings[adHash];
    const clusterData = clusterResult.embeddings[adHash];
    
    if (embeddingData?.embedding) {
      // Find video or image file
      let videoPath = '';
      const videoFile = path.join(absoluteCreativesDir, 'videos', `${clusterData.adId}.mp4`);
      const imageFile = path.join(absoluteCreativesDir, 'images', `${clusterData.adId}.jpg`);
      const imagePngFile = path.join(absoluteCreativesDir, 'images', `${clusterData.adId}.png`);
      
      if (fs.existsSync(videoFile)) {
        videoPath = videoFile;
      } else if (fs.existsSync(imageFile)) {
        videoPath = imageFile;
      } else if (fs.existsSync(imagePngFile)) {
        videoPath = imagePngFile;
      }

      vectors.push(embeddingData.embedding);
      metadata.push({
        adHash,
        adId: clusterData.adId,
        description: clusterData.description,
        clusterId: clusterData.clusterId,
        videoPath,
      });
    }
  }

  logger.info({ points: vectors.length }, 'Running UMAP dimensionality reduction');

  // Run UMAP to reduce to 2D
  const umap = new UMAP({
    nComponents: 2,
    nNeighbors: Math.min(15, Math.floor(vectors.length / 2)),
    minDist: 0.1,
    spread: 1.0,
  });

  const reduced = umap.fit(vectors);

  // Build cluster labels map
  const clusterLabels = new Map<number, string>();
  clusterLabels.set(-1, 'Noise (unclustered)');
  for (const cluster of clusterResult.clusters) {
    clusterLabels.set(cluster.clusterId, `Cluster ${cluster.clusterId}: ${cluster.label.substring(0, 50)}...`);
  }

  // Build visualization points
  const points: VisualizationPoint[] = reduced.map((coords, i) => ({
    x: coords[0],
    y: coords[1],
    adId: metadata[i].adId,
    adHash: metadata[i].adHash,
    description: metadata[i].description,
    clusterId: metadata[i].clusterId,
    clusterLabel: clusterLabels.get(metadata[i].clusterId) || 'Unknown',
    videoPath: metadata[i].videoPath,
  }));

  // Generate HTML
  const html = generateHTML(points, clusterResult, clusterLabels);
  
  // Ensure output directory exists
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(outputPath, html, 'utf8');

  logger.info({ outputPath }, 'Visualization saved');
}

function generateHTML(
  points: VisualizationPoint[],
  clusterResult: ClusterResult,
  clusterLabels: Map<number, string>
): string {
  // Group points by cluster for Plotly traces
  const clusterGroups = new Map<number, VisualizationPoint[]>();
  
  for (const point of points) {
    if (!clusterGroups.has(point.clusterId)) {
      clusterGroups.set(point.clusterId, []);
    }
    clusterGroups.get(point.clusterId)!.push(point);
  }

  // Build Plotly traces with customdata for video paths
  const traces: string[] = [];
  
  // Sort cluster IDs (noise last)
  const sortedClusterIds = Array.from(clusterGroups.keys()).sort((a, b) => {
    if (a === -1) return 1;
    if (b === -1) return -1;
    return a - b;
  });

  for (const clusterId of sortedClusterIds) {
    const clusterPoints = clusterGroups.get(clusterId)!;
    const color = clusterId === -1 ? NOISE_COLOR : CLUSTER_COLORS[clusterId % CLUSTER_COLORS.length];
    const label = clusterLabels.get(clusterId) || `Cluster ${clusterId}`;

    traces.push(`{
      x: [${clusterPoints.map(p => p.x.toFixed(4)).join(', ')}],
      y: [${clusterPoints.map(p => p.y.toFixed(4)).join(', ')}],
      mode: 'markers',
      type: 'scatter',
      name: '${label.replace(/'/g, "\\'")}',
      text: [${clusterPoints.map(p => `'${p.adId}: ${p.description.substring(0, 80).replace(/'/g, "\\'").replace(/\n/g, ' ')}...'`).join(', ')}],
      customdata: [${clusterPoints.map(p => `{adId: '${p.adId}', videoPath: '${p.videoPath.replace(/'/g, "\\'")}', description: \`${p.description.replace(/`/g, "'").replace(/\\/g, "\\\\")}\`}`).join(', ')}],
      hoverinfo: 'text+name',
      marker: {
        color: '${color}',
        size: ${clusterId === -1 ? 10 : 14},
        opacity: ${clusterId === -1 ? 0.6 : 0.9},
        line: {
          color: '${clusterId === -1 ? '#999' : '#fff'}',
          width: 2
        },
        symbol: 'circle'
      }
    }`);
  }

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Ad Creative Embeddings Visualization</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    * {
      margin: 0;
      padding: 0;
      box-sizing: border-box;
    }
    
    body {
      font-family: 'SF Pro Display', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
      min-height: 100vh;
      color: #e4e4e7;
    }
    
    .container {
      max-width: 1600px;
      margin: 0 auto;
      padding: 2rem;
    }
    
    header {
      text-align: center;
      margin-bottom: 2rem;
    }
    
    h1 {
      font-size: 2.5rem;
      font-weight: 700;
      background: linear-gradient(90deg, #60a5fa, #a78bfa, #f472b6);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 0.5rem;
    }
    
    .subtitle {
      color: #94a3b8;
      font-size: 1.1rem;
    }
    
    .click-hint {
      color: #60a5fa;
      font-size: 0.95rem;
      margin-top: 0.5rem;
    }
    
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 1rem;
      margin-bottom: 2rem;
    }
    
    .stat-card {
      background: rgba(255, 255, 255, 0.05);
      backdrop-filter: blur(10px);
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 1rem;
      padding: 1.5rem;
      text-align: center;
    }
    
    .stat-value {
      font-size: 2.5rem;
      font-weight: 700;
      color: #60a5fa;
    }
    
    .stat-label {
      color: #94a3b8;
      font-size: 0.9rem;
      margin-top: 0.5rem;
    }
    
    .chart-container {
      background: rgba(255, 255, 255, 0.03);
      backdrop-filter: blur(10px);
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 1rem;
      padding: 1rem;
      margin-bottom: 2rem;
    }
    
    #scatter-plot {
      width: 100%;
      height: 700px;
      cursor: pointer;
    }
    
    /* Video Modal */
    .modal-overlay {
      display: none;
      position: fixed;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      background: rgba(0, 0, 0, 0.9);
      z-index: 1000;
      justify-content: center;
      align-items: center;
    }
    
    .modal-overlay.active {
      display: flex;
    }
    
    .modal-content {
      background: #1a1a2e;
      border-radius: 1rem;
      max-width: 900px;
      width: 90%;
      max-height: 90vh;
      overflow: hidden;
      position: relative;
      box-shadow: 0 25px 80px rgba(0, 0, 0, 0.5);
    }
    
    .modal-close {
      position: absolute;
      top: 1rem;
      right: 1rem;
      background: rgba(255, 255, 255, 0.1);
      border: none;
      color: #fff;
      width: 40px;
      height: 40px;
      border-radius: 50%;
      font-size: 1.5rem;
      cursor: pointer;
      z-index: 10;
      transition: background 0.2s;
    }
    
    .modal-close:hover {
      background: rgba(255, 255, 255, 0.2);
    }
    
    .modal-video-container {
      width: 100%;
      background: #000;
    }
    
    .modal-video-container video,
    .modal-video-container img {
      width: 100%;
      max-height: 60vh;
      object-fit: contain;
    }
    
    .modal-info {
      padding: 1.5rem;
    }
    
    .modal-ad-id {
      color: #60a5fa;
      font-size: 0.9rem;
      margin-bottom: 0.5rem;
    }
    
    .modal-description {
      color: #e4e4e7;
      line-height: 1.6;
      font-size: 0.95rem;
    }
    
    .clusters-section {
      margin-top: 2rem;
    }
    
    .clusters-section h2 {
      font-size: 1.5rem;
      margin-bottom: 1rem;
      color: #f1f5f9;
    }
    
    .cluster-cards {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
      gap: 1rem;
    }
    
    .cluster-card {
      background: rgba(255, 255, 255, 0.05);
      backdrop-filter: blur(10px);
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 1rem;
      padding: 1.5rem;
      transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .cluster-card:hover {
      transform: translateY(-2px);
      box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
    }
    
    .cluster-header {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      margin-bottom: 1rem;
    }
    
    .cluster-dot {
      width: 16px;
      height: 16px;
      border-radius: 50%;
    }
    
    .cluster-name {
      font-weight: 600;
      font-size: 1.1rem;
    }
    
    .cluster-count {
      background: rgba(96, 165, 250, 0.2);
      color: #60a5fa;
      padding: 0.25rem 0.75rem;
      border-radius: 999px;
      font-size: 0.85rem;
      margin-left: auto;
    }
    
    .cluster-description {
      color: #94a3b8;
      font-size: 0.9rem;
      line-height: 1.6;
    }
    
    footer {
      text-align: center;
      margin-top: 3rem;
      padding: 2rem;
      color: #64748b;
      font-size: 0.9rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Ad Creative Embeddings</h1>
      <p class="subtitle">UMAP visualization of Gemini-generated descriptions clustered with HDBSCAN</p>
      <p class="click-hint">💡 Click on any point to view the video/image</p>
    </header>
    
    <div class="stats-grid">
      <div class="stat-card">
        <div class="stat-value">${clusterResult.totalAds}</div>
        <div class="stat-label">Total Ads</div>
      </div>
      <div class="stat-card">
        <div class="stat-value">${clusterResult.clusterCount}</div>
        <div class="stat-label">Clusters Found</div>
      </div>
      <div class="stat-card">
        <div class="stat-value">${clusterResult.clusteredAds}</div>
        <div class="stat-label">Clustered Ads</div>
      </div>
      <div class="stat-card">
        <div class="stat-value">${clusterResult.noiseAds}</div>
        <div class="stat-label">Noise Points</div>
      </div>
    </div>
    
    <div class="chart-container">
      <div id="scatter-plot"></div>
    </div>
    
    <div class="clusters-section">
      <h2>Cluster Details</h2>
      <div class="cluster-cards">
        ${clusterResult.clusters.map((cluster, i) => `
        <div class="cluster-card">
          <div class="cluster-header">
            <div class="cluster-dot" style="background: ${CLUSTER_COLORS[i % CLUSTER_COLORS.length]}"></div>
            <span class="cluster-name">Cluster ${cluster.clusterId}</span>
            <span class="cluster-count">${cluster.adCount} ads</span>
          </div>
          <p class="cluster-description">${cluster.label}</p>
        </div>
        `).join('')}
      </div>
    </div>
    
    <footer>
      Generated on ${new Date().toLocaleString()} • Powered by Gemini 2.0 Flash + HDBSCAN + UMAP
    </footer>
  </div>
  
  <!-- Video Modal -->
  <div class="modal-overlay" id="videoModal">
    <div class="modal-content">
      <button class="modal-close" onclick="closeModal()">&times;</button>
      <div class="modal-video-container" id="videoContainer"></div>
      <div class="modal-info">
        <div class="modal-ad-id" id="modalAdId"></div>
        <p class="modal-description" id="modalDescription"></p>
      </div>
    </div>
  </div>
  
  <script>
    const traces = [${traces.join(',\n      ')}];
    
    const layout = {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: '#e4e4e7', family: 'SF Pro Display, -apple-system, sans-serif' },
      xaxis: {
        title: 'UMAP Dimension 1',
        gridcolor: 'rgba(255,255,255,0.1)',
        zerolinecolor: 'rgba(255,255,255,0.2)',
      },
      yaxis: {
        title: 'UMAP Dimension 2',
        gridcolor: 'rgba(255,255,255,0.1)',
        zerolinecolor: 'rgba(255,255,255,0.2)',
      },
      legend: {
        orientation: 'h',
        y: -0.15,
        bgcolor: 'rgba(0,0,0,0)',
      },
      margin: { t: 20, r: 20, b: 80, l: 60 },
      hovermode: 'closest',
    };
    
    const config = {
      responsive: true,
      displayModeBar: true,
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
    };
    
    Plotly.newPlot('scatter-plot', traces, layout, config);
    
    // Click handler for points
    document.getElementById('scatter-plot').on('plotly_click', function(data) {
      const point = data.points[0];
      if (point && point.customdata) {
        const { adId, videoPath, description } = point.customdata;
        openModal(adId, videoPath, description);
      }
    });
    
    function openModal(adId, videoPath, description) {
      const modal = document.getElementById('videoModal');
      const container = document.getElementById('videoContainer');
      const adIdEl = document.getElementById('modalAdId');
      const descEl = document.getElementById('modalDescription');
      
      adIdEl.textContent = 'Ad ID: ' + adId;
      descEl.textContent = description;
      
      // Clear previous content
      container.innerHTML = '';
      
      if (videoPath) {
        const isVideo = videoPath.endsWith('.mp4');
        
        if (isVideo) {
          const video = document.createElement('video');
          video.src = 'file://' + videoPath;
          video.controls = true;
          video.autoplay = true;
          video.style.width = '100%';
          container.appendChild(video);
        } else {
          const img = document.createElement('img');
          img.src = 'file://' + videoPath;
          img.alt = 'Ad Creative';
          container.appendChild(img);
        }
      } else {
        container.innerHTML = '<p style="padding: 2rem; text-align: center; color: #94a3b8;">No media file found</p>';
      }
      
      modal.classList.add('active');
    }
    
    function closeModal() {
      const modal = document.getElementById('videoModal');
      const container = document.getElementById('videoContainer');
      
      // Stop video if playing
      const video = container.querySelector('video');
      if (video) {
        video.pause();
      }
      
      modal.classList.remove('active');
    }
    
    // Close modal on overlay click
    document.getElementById('videoModal').addEventListener('click', function(e) {
      if (e.target === this) {
        closeModal();
      }
    });
    
    // Close modal on Escape key
    document.addEventListener('keydown', function(e) {
      if (e.key === 'Escape') {
        closeModal();
      }
    });
  </script>
</body>
</html>`;
}

// CLI runner
if (require.main === module) {
  const args = process.argv.slice(2);
  const clusterPath = args[0] || 'output/clusters.json';
  const cachePath = args[1] || 'output/embeddings-cache.json';
  const outputPath = args[2] || 'output/visualization.html';
  const creativesDir = args[3] || 'output/creatives';

  generateVisualization(clusterPath, cachePath, outputPath, creativesDir)
    .then(() => {
      console.log(`✅ Visualization saved to ${outputPath}`);
      console.log(`   Open in browser: file://${path.resolve(outputPath)}`);
    })
    .catch(err => {
      console.error('Failed to generate visualization:', err);
      process.exit(1);
    });
}
