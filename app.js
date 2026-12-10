/**
 * Canopy.AI — Bengaluru Urban Green Space Landing Page Logic
 * Interactive GIS grid, NDVI sensitivity simulation, tile explorer & modal
 */

document.addEventListener('DOMContentLoaded', () => {
  // 1. Navbar scroll effect
  const navbar = document.getElementById('navbar');
  window.addEventListener('scroll', () => {
    if (window.scrollY > 40) {
      navbar.classList.add('scrolled');
    } else {
      navbar.classList.remove('scrolled');
    }
  });

  const customDashboard = new URLSearchParams(window.location.search).get('dashboard');
  try {
    const setting = customDashboard || localStorage.getItem('canopy_dashboard_url');
    const base = setting && new URL(setting, window.location.href);
    if (base && (base.protocol === 'http:' || base.protocol === 'https:')) {
      for (const link of document.querySelectorAll('[data-dashboard-link]')) {
        const url = new URL(base.href);
        for (const [name, value] of new URL(link.href).searchParams) url.searchParams.set(name, value);
        link.href = url.href;
      }
    }
  } catch (err) {
    console.warn('Using the default dashboard address.', err);
  }

  let allTiles = [];

  fetch('tile_data.json')
    .then(res => {
      if (!res.ok) throw new Error(`Tile data request returned ${res.status}`);
      return res.json();
    })
    .then(data => {
      allTiles = data;
      updateDynamicCounters(allTiles);
      initGISGrid(allTiles);
      initTileGallery(allTiles);
      initNdviSimulator(allTiles);
    })
    .catch(err => {
      console.warn('Could not load tile_data.json via fetch, using default sample set:', err);
      // Fallback sample set in case opened directly via file:// protocol
      document.getElementById('previewSource').hidden = false;
      allTiles = generateSampleTiles();
      updateDynamicCounters(allTiles);
      initGISGrid(allTiles);
      initTileGallery(allTiles);
      initNdviSimulator(allTiles);
    });

  function updateDynamicCounters(tiles) {
    if (!tiles || !tiles.length) return;
    const totalEl = document.querySelector('[data-counter="169"]');
    if (totalEl) totalEl.textContent = tiles.length;
  }

  // 3. Simulated GIS Grid
  const gisGrid = document.getElementById('gisGrid');
  const inspCard = document.getElementById('inspectorCard');
  const inspTileId = document.getElementById('inspTileId');
  const inspClass = document.getElementById('inspClass');
  const inspConf = document.getElementById('inspConf');
  const inspNdvi = document.getElementById('inspNdvi');

  let currentLayer = 'pred'; // 'pred', 'ndvi', 'sat'

  function initGISGrid(tiles) {
    if (!gisGrid) return;
    gisGrid.innerHTML = '';

    tiles.forEach(tile => {
      const cell = document.createElement('button');
      cell.type = 'button';
      cell.className = 'gis-tile-cell';
      cell.setAttribute('aria-label', `Inspect ${tile.id}`);
      cell.dataset.id = tile.id;
      cell.dataset.label = tile.label;
      cell.dataset.ndvi = tile.ndvi;
      cell.dataset.conf = tile.conf;

      applyLayerColor(cell, tile, currentLayer);

      cell.addEventListener('mouseenter', () => updateInspector(tile));
      cell.addEventListener('focus', () => updateInspector(tile));
      cell.addEventListener('click', () => openTileModal(tile));

      gisGrid.appendChild(cell);
    });
  }

  function applyLayerColor(element, tile, layer) {
    if (layer === 'pred') {
      if (tile.label === 'green') {
        element.style.background = '#4a7c59';
        element.style.border = '1px solid #3c6350';
        element.style.boxShadow = 'none';
      } else {
        element.style.background = '#334155';
        element.style.border = '1px solid #1e293b';
        element.style.boxShadow = 'none';
      }
    } else if (layer === 'ndvi') {
      const v = Math.max(0, Math.min(1, (tile.ndvi + 0.1) / 0.7)); // scale ~ -0.1 to 0.6
      const r = Math.round(140 * (1 - v) + 50);
      const g = Math.round(120 * v + 50);
      const b = 60;
      element.style.background = `rgb(${r}, ${g}, ${b})`;
      element.style.border = '1px solid rgba(255,255,255,0.06)';
      element.style.boxShadow = 'none';
    } else if (layer === 'sat') {
      const color = tile.label === 'green' ? '#284b35' : '#475569';
      element.style.background = `${color} url("assets/tiles/${tile.id}.png") center / 116%`;
      element.style.border = '1px solid #101b17';
      element.style.boxShadow = 'none';
    }
  }

  function updateInspector(tile) {
    if (!inspCard) return;
    inspTileId.textContent = tile.id;
    inspClass.textContent = tile.label === 'green' ? 'Green Canopy' : 'Urban / Impervious';
    inspClass.className = tile.label === 'green' ? 'text-green' : '';
    inspConf.textContent = `${tile.conf}%`;
    inspNdvi.textContent = tile.ndvi.toFixed(4);

    const badge = inspCard.querySelector('.inspector-badge');
    if (badge) {
      if (tile.label === 'green') {
        badge.textContent = 'Lush Canopy Detected';
        badge.className = 'inspector-badge green-badge';
      } else {
        badge.textContent = 'Urban Surface';
        badge.className = 'inspector-badge slate-badge';
      }
    }
  }

  // Layer buttons
  const btnPred = document.getElementById('btnPredLayer');
  const btnNdvi = document.getElementById('btnNdviLayer');
  const btnSat = document.getElementById('btnSatLayer');
  const layerBtns = [btnPred, btnNdvi, btnSat];

  function setLayer(layer, activeBtn) {
    currentLayer = layer;
    layerBtns.forEach(button => {
      if (!button) return;
      const active = button === activeBtn;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    });

    const cells = document.querySelectorAll('.gis-tile-cell');
    cells.forEach(cell => {
      const tile = allTiles.find(t => t.id === cell.dataset.id);
      if (tile) applyLayerColor(cell, tile, currentLayer);
    });
  }

  if (btnPred) btnPred.addEventListener('click', () => setLayer('pred', btnPred));
  if (btnNdvi) btnNdvi.addEventListener('click', () => setLayer('ndvi', btnNdvi));
  if (btnSat) btnSat.addEventListener('click', () => setLayer('sat', btnSat));

  // 4. Tile Gallery Section
  const gallery = document.getElementById('tileGallery');
  const filterBtns = document.querySelectorAll('.filter-btn');

  function initTileGallery(tiles) {
    if (!gallery) return;
    renderGallery(tiles.slice(0, 16)); // show top 16 curated tiles
  }

  function renderGallery(tiles) {
    gallery.innerHTML = '';
    tiles.forEach(tile => {
      const isGreen = tile.label === 'green';
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'tile-gallery-card';
      card.setAttribute('aria-label', `Inspect ${tile.id}`);

      // Use copied previews or fallback
      const imgSrc = `assets/tiles/${tile.id}.png`;

      card.innerHTML = `
        <span class="tile-img-container">
          <img src="${imgSrc}" alt="${tile.id}" onerror="this.src='data:image/svg+xml;utf8,<svg xmlns=\\'http://www.w3.org/2000/svg\\' width=\\'200\\' height=\\'200\\' viewBox=\\'0 0 200 200\\'><rect width=\\'200\\' height=\\'200\\' fill=\\'${isGreen ? '%231a472a' : '%23475569'}\\'/><text x=\\'50%\\' y=\\'50%\\' fill=\\'white\\' font-size=\\'12\\' text-anchor=\\'middle\\' dominant-baseline=\\'middle\\'>${tile.id}</text></svg>'">
          <span class="tile-overlay-chip ${isGreen ? 'chip-green' : 'chip-slate'}">
            ${isGreen ? 'Green Space' : 'Urban Surface'}
          </span>
        </span>
        <span class="tile-card-info">
          <span class="tile-card-name">${tile.id}</span>
          <span class="tile-card-stats">
            <span>NDVI: <strong>${tile.ndvi.toFixed(3)}</strong></span>
            <span>Conf: <strong>${tile.conf}%</strong></span>
          </span>
        </span>
      `;

      card.addEventListener('click', () => openTileModal(tile));
      gallery.appendChild(card);
    });
  }

  filterBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      filterBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');

      const filter = btn.dataset.filter;
      let filtered = allTiles;
      if (filter === 'green') {
        filtered = allTiles.filter(t => t.label === 'green');
      } else if (filter === 'non_green') {
        filtered = allTiles.filter(t => t.label === 'non_green');
      }
      renderGallery(filtered.slice(0, 16));
    });
  });

  // 5. NDVI Sensitivity Simulator
  const ndviSlider = document.getElementById('ndviSlider');
  const threshValDisplay = document.getElementById('threshValDisplay');
  const simGreenCount = document.getElementById('simGreenCount');
  const simAreaKm2 = document.getElementById('simAreaKm2');
  const simStatus = document.getElementById('simStatus');

  function initNdviSimulator(tiles) {
    if (!ndviSlider) return;

    function updateThreshold() {
      const thresh = parseFloat(ndviSlider.value);
      threshValDisplay.textContent = thresh.toFixed(2);

      const greenCount = tiles.filter(t => t.ndvi > thresh).length;
      const pct = ((greenCount / tiles.length) * 100).toFixed(1);

      // 256px * 10m = 2560m = 2.56 km. Area of tile = 2.56 * 2.56 = 6.5536 km2
      const area = (greenCount * 6.5536).toFixed(1);

      simGreenCount.textContent = `${greenCount} / ${tiles.length} (${pct}%)`;
      simAreaKm2.innerHTML = `${area} km&sup2;`;

      if (thresh < 0.25) {
        simStatus.textContent = 'Permissive screen';
        simStatus.className = 'badge-pill';
        simStatus.style.background = 'rgba(255, 255, 255, 0.05)';
        simStatus.style.color = '#cbd5e1';
      } else if (thresh > 0.38) {
        simStatus.textContent = 'Strict screen';
        simStatus.className = 'badge-pill';
        simStatus.style.background = 'rgba(255, 255, 255, 0.05)';
        simStatus.style.color = '#cbd5e1';
      } else {
        simStatus.textContent = 'Near the 0.30 baseline';
        simStatus.className = 'badge-pill optimal';
        simStatus.style.background = 'rgba(74, 124, 89, 0.2)';
        simStatus.style.color = '#8fae9b';
      }
    }
    ndviSlider.addEventListener('input', updateThreshold);
    updateThreshold();
  }

  // 6. Evaluation Plots Tab Switcher
  const plotTabs = document.querySelectorAll('.plot-tab');
  const paneEvalReport = document.getElementById('paneEvalReport');
  const paneTrainingCurves = document.getElementById('paneTrainingCurves');

  plotTabs.forEach(tab => {
    tab.addEventListener('click', () => {
      plotTabs.forEach(t => t.classList.remove('active'));
      tab.classList.add('active');

      const target = tab.dataset.tab;
      if (target === 'evalReport') {
        paneEvalReport.classList.add('active');
        paneTrainingCurves.classList.remove('active');
      } else {
        paneEvalReport.classList.remove('active');
        paneTrainingCurves.classList.add('active');
      }
    });
  });

  // 7. Tile Modal
  const modal = document.getElementById('tileModal');
  const modalClose = document.getElementById('modalClose');
  const modalImg = document.getElementById('modalImg');
  const modalBadge = document.getElementById('modalBadge');
  const modalTileId = document.getElementById('modalTileId');
  const modalCaption = document.getElementById('modalCaption');
  const modalPred = document.getElementById('modalPred');
  const modalTrue = document.getElementById('modalTrue');
  const modalConf = document.getElementById('modalConf');
  const modalNdvi = document.getElementById('modalNdvi');
  const modalGeo = document.getElementById('modalGeo');

  function openTileModal(tile) {
    if (!modal) return;
    const isGreen = tile.label === 'green';
    modalTileId.textContent = tile.id;
    modalImg.src = `assets/tiles/${tile.id}.png`;
    modalBadge.textContent = isGreen ? 'Green Canopy' : 'Urban Impervious';
    modalBadge.style.background = isGreen ? 'rgba(50, 95, 68, 0.85)' : 'rgba(71, 85, 105, 0.85)';
    modalBadge.style.color = '#f1f5f9';

    modalCaption.textContent = isGreen
      ? 'High photosynthetic activity and dense near-infrared reflectance signature.'
      : 'Asphalt, concrete, rooftop structures, or cleared urban land.';

    modalPred.textContent = isGreen ? 'Green Space' : 'Urban / Non-Green';
    modalPred.className = isGreen ? 'text-green' : '';
    modalTrue.textContent = (tile.true_label || tile.label) === 'green' ? 'Green Space' : 'Urban / Non-Green';
    modalConf.textContent = `${tile.conf}%`;
    modalNdvi.textContent = tile.ndvi.toFixed(4);
    modalGeo.textContent = `${tile.left || '77.52'}\u00B0E, ${tile.top || '13.04'}\u00B0N`;

    modal.showModal();
  }

  if (modalClose) {
    modalClose.addEventListener('click', () => modal.close());
  }
  if (modal) {
    modal.addEventListener('click', (e) => {
      if (e.target === modal) modal.close();
    });
  }

  // 8. Fallback generator in case of direct local file usage
  function generateSampleTiles() {
    const samples = [];
    const greenIds = [
      'tile_00000_00000', 'tile_00000_00256', 'tile_00000_00512',
      'tile_00256_00000', 'tile_00256_00256'
    ];
    for (let i = 0; i < 169; i++) {
      const r = Math.floor(i / 13) * 256;
      const c = (i % 13) * 256;
      const id = `tile_${String(r).padStart(5, '0')}_${String(c).padStart(5, '0')}`;
      const isGreen = greenIds.includes(id) || (i % 7 === 0);
      samples.push({
        id,
        label: isGreen ? 'green' : 'non_green',
        true_label: isGreen ? 'green' : 'non_green',
        conf: isGreen ? 99.8 : 98.4,
        ndvi: isGreen ? 0.342 : 0.245,
        correct: true,
        left: 77.45 + (c / 10000),
        top: 13.14 - (r / 10000)
      });
    }
    return samples;
  }
});
