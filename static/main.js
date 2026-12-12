document.addEventListener('DOMContentLoaded', () => {
    // DOM Element References
    const statusBadge = document.getElementById('system-status-badge');
    const categorySelect = document.getElementById('category-select');
    const presetContainer = document.getElementById('preset-buttons');
    const rgbDropzone = document.getElementById('rgb-dropzone');
    const rgbInput = document.getElementById('rgb-file-input');
    const rgbPreview = document.getElementById('rgb-preview');
    const rgbContent = document.getElementById('rgb-dropzone-content');

    const xyzDropzone = document.getElementById('xyz-dropzone');
    const xyzInput = document.getElementById('xyz-file-input');
    const xyzInfoBox = document.getElementById('xyz-preview-info');
    const xyzFileName = document.getElementById('xyz-file-name');
    const xyzContent = document.getElementById('xyz-dropzone-content');

    const analyzeBtn = document.getElementById('analyze-btn');
    const btnText = analyzeBtn.querySelector('.btn-text');
    const spinner = analyzeBtn.querySelector('.spinner');

    const resultCard = document.getElementById('result-summary-card');
    const resultBadge = document.getElementById('result-badge');
    const scoreVal = document.getElementById('score-value');
    const thresholdVal = document.getElementById('threshold-value');
    const meterFill = document.getElementById('meter-fill');

    const vitNorm = document.getElementById('vit-norm');
    const mambaNorm = document.getElementById('mamba-norm');
    const weightRgbVal = document.getElementById('weight-rgb-val');
    const weightXyzVal = document.getElementById('weight-xyz-val');
    const barRgb = document.getElementById('bar-rgb');
    const barXyz = document.getElementById('bar-xyz');
    const svddDecision = document.getElementById('svdd-decision');

    let selectedPresetRGB = null;
    let selectedPresetXYZ = null;

    // Check System Health & Load Presets
    fetch('/api/health')
        .then(res => res.json())
        .then(data => {
            if (data.checkpoint_loaded) {
                statusBadge.innerHTML = `<span class="status-indicator active"></span><span class="status-text">PyTorch Engine: Active (${data.default_threshold} threshold)</span>`;
            } else {
                statusBadge.innerHTML = `<span class="status-indicator error"></span><span class="status-text">Engine Degraded: ${data.error || 'No Checkpoint'}</span>`;
            }
        })
        .catch(() => {
            statusBadge.innerHTML = `<span class="status-indicator error"></span><span class="status-text">Server Offline</span>`;
        });

    function loadPresetSamples(cat) {
        presetContainer.innerHTML = '<span class="file-info">Loading sample presets...</span>';
        fetch(`/api/preset_samples?category=${cat}`)
            .then(res => res.json())
            .then(data => {
                presetContainer.innerHTML = '';
                if (!data.samples || data.samples.length === 0) {
                    presetContainer.innerHTML = '<span class="file-info">No presets available for this category</span>';
                    return;
                }
                data.samples.forEach(s => {
                    const btn = document.createElement('button');
                    btn.className = 'preset-btn';
                    btn.type = 'button';
                    btn.innerHTML = `
                        <span>${s.defect_type.toUpperCase()} #${s.filename.split('.')[0]}</span>
                        <span class="tag ${s.defect_type}">${s.defect_type}</span>
                    `;
                    btn.addEventListener('click', () => {
                        selectedPresetRGB = s.rgb_path;
                        selectedPresetXYZ = s.xyz_path;
                        rgbInput.value = '';
                        xyzInput.value = '';

                        // Show preset preview info
                        rgbContent.classList.add('hidden');
                        rgbPreview.src = `/static/placeholder.png`; // Fallback image display
                        rgbPreview.classList.remove('hidden');
                        rgbPreview.alt = `Preset ${s.defect_type} RGB`;

                        // Fetch or display preset image directly
                        rgbPreview.src = `/dataset_file?path=${encodeURIComponent(s.rgb_path)}`;

                        xyzContent.classList.add('hidden');
                        xyzInfoBox.classList.remove('hidden');
                        xyzFileName.textContent = `Preset 3D: ${s.filename}`;

                        // Highlight active button
                        document.querySelectorAll('.preset-btn').forEach(b => b.style.borderColor = '');
                        btn.style.borderColor = 'var(--accent-cyan)';
                    });
                    presetContainer.appendChild(btn);
                });
            })
            .catch(() => {
                presetContainer.innerHTML = '<span class="file-info">Preset loading failed</span>';
            });
    }

    loadPresetSamples(categorySelect.value);
    categorySelect.addEventListener('change', (e) => {
        selectedPresetRGB = null;
        selectedPresetXYZ = null;
        loadPresetSamples(e.target.value);
    });

    // File Dropzone Event Listeners
    rgbDropzone.addEventListener('click', () => rgbInput.click());
    rgbInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) {
            selectedPresetRGB = null;
            selectedPresetXYZ = null;
            const file = e.target.files[0];
            const reader = new FileReader();
            reader.onload = (event) => {
                rgbContent.classList.add('hidden');
                rgbPreview.src = event.target.result;
                rgbPreview.classList.remove('hidden');
            };
            reader.readAsDataURL(file);
        }
    });

    xyzDropzone.addEventListener('click', () => xyzInput.click());
    xyzInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) {
            const file = e.target.files[0];
            xyzContent.classList.add('hidden');
            xyzInfoBox.classList.remove('hidden');
            xyzFileName.textContent = file.name;
        }
    });

    // Handle Analysis Submit
    analyzeBtn.addEventListener('click', () => {
        const formData = new FormData();
        formData.append('category', categorySelect.value);

        if (rgbInput.files[0]) {
            formData.append('rgb_file', rgbInput.files[0]);
        } else if (selectedPresetRGB) {
            formData.append('preset_rgb_path', selectedPresetRGB);
        } else {
            alert('Please select a quick preset sample or upload an RGB image!');
            return;
        }

        if (xyzInput.files[0]) {
            formData.append('xyz_file', xyzInput.files[0]);
        } else if (selectedPresetXYZ) {
            formData.append('preset_xyz_path', selectedPresetXYZ);
        }

        // Set Loading UI State
        btnText.textContent = 'RUNNING INFERENCE...';
        spinner.classList.remove('hidden');
        analyzeBtn.disabled = true;

        fetch('/api/analyze', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                alert(`Analysis Error: ${data.error}`);
                return;
            }

            // Update Result Card UI
            resultCard.className = `result-card ${data.status_class}`;
            resultBadge.textContent = data.label;
            scoreVal.textContent = data.anomaly_score.toFixed(4);
            thresholdVal.textContent = data.threshold.toFixed(4);

            // Update Meter Gauge dynamically
            const maxScale = Math.max(data.threshold * 2.5, 0.5);
            const meterPct = Math.min(Math.max((data.anomaly_score / maxScale) * 100, 0), 100);
            meterFill.style.width = `${meterPct}%`;

            // Update Pipeline Stage Breakdown UI
            const stages = data.pipeline_stages;
            vitNorm.textContent = stages.vit.norm.toFixed(4);
            mambaNorm.textContent = stages.mamba.norm.toFixed(4);

            const rgbPct = (stages.fusion.rgb_weight * 100).toFixed(1);
            const xyzPct = (stages.fusion.xyz_weight * 100).toFixed(1);
            weightRgbVal.textContent = `${rgbPct}%`;
            weightXyzVal.textContent = `${xyzPct}%`;
            barRgb.style.width = `${rgbPct}%`;
            barXyz.style.width = `${xyzPct}%`;

            svddDecision.textContent = stages.svdd.decision;
            svddDecision.style.color = data.is_anomaly ? 'var(--accent-anomaly)' : 'var(--accent-normal)';
        })
        .catch(err => {
            alert(`Server Communication Error: ${err.message}`);
        })
        .finally(() => {
            btnText.textContent = 'ANALYZE COMPONENT';
            spinner.classList.add('hidden');
            analyzeBtn.disabled = false;
        });
    });
});
