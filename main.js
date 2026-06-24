// VisionFlow Client Application Logic

document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const socketStatus = document.getElementById('statusIndicator');
    const sourceSelect = document.getElementById('sourceSelect');
    const uploadContainer = document.getElementById('uploadContainer');
    const videoUpload = document.getElementById('videoUpload');
    const uploadBtn = document.getElementById('uploadBtn');
    const fileName = document.getElementById('fileName');
    const modelSelect = document.getElementById('modelSelect');
    const trackerSelect = document.getElementById('trackerSelect');
    const confThreshold = document.getElementById('confThreshold');
    const confVal = document.getElementById('confVal');
    const iouThreshold = document.getElementById('iouThreshold');
    const iouVal = document.getElementById('iouVal');
    const classFilters = document.getElementById('classFilters');
    const selectAllClasses = document.getElementById('selectAllClasses');
    
    const metricActiveTracks = document.getElementById('metricActiveTracks');
    const metricTotalDetections = document.getElementById('metricTotalDetections');
    const metricFPS = document.getElementById('metricFPS');
    const metricLatency = document.getElementById('metricLatency');
    
    const videoFeed = document.getElementById('videoFeed');
    const videoPlaceholder = document.getElementById('videoPlaceholder');
    const toggleStreamBtn = document.getElementById('toggleStreamBtn');
    const logContainer = document.getElementById('logContainer');
    const clearLogsBtn = document.getElementById('clearLogsBtn');

    // State Variables
    let ws = null;
    let isStreamPaused = false;
    let timelineChart = null;
    let distributionChart = null;
    
    // Unique tracked targets seen: Map of track_id => class_name
    const seenTracks = new Map();
    // Rolling queue of active target counts for the timeline chart
    const timelineLabels = [];
    const timelineData = [];
    const maxTimelinePoints = 20;
    
    // Connect WebSocket
    function connectWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws`;
        
        console.log(`Connecting to WebSocket: ${wsUrl}`);
        ws = new WebSocket(wsUrl);
        
        ws.onopen = () => {
            console.log('WebSocket connected.');
            socketStatus.className = 'status-badge status-online';
            socketStatus.innerHTML = '<i class="fa-solid fa-circle"></i> Online';
            addLogEntry('Connected to VisionFlow backend.', 'system');
            
            // Sync current settings to backend
            sendConfig();
        };
        
        ws.onclose = () => {
            console.log('WebSocket disconnected. Reconnecting in 3 seconds...');
            socketStatus.className = 'status-badge status-offline';
            socketStatus.innerHTML = '<i class="fa-solid fa-circle"></i> Reconnecting...';
            addLogEntry('Disconnected from backend. Reconnecting...', 'system');
            setTimeout(connectWebSocket, 3000);
        };
        
        ws.onerror = (err) => {
            console.error('WebSocket error:', err);
        };
        
        ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            if (data.system_log) {
                addLogEntry(data.system_log, 'system');
                return;
            }
            handleTelemetry(data);
        };
    }

    // Handle incoming telemetry data
    function handleTelemetry(data) {
        // Update metric values in dashboard
        metricActiveTracks.innerText = data.active_tracks;
        metricFPS.innerText = data.fps.toFixed(1);
        metricLatency.innerText = `${data.latency_ms.toFixed(0)} ms`;
        
        // Record all new tracks in the log and track history
        data.detections.forEach(det => {
            if (!seenTracks.has(det.id)) {
                seenTracks.set(det.id, det.class);
                addLogEntry(`Target #${det.id} [${det.class}] initialized (Conf: ${(det.conf * 100).toFixed(0)}%)`, 'track');
            }
        });
        
        metricTotalDetections.innerText = seenTracks.size;
        
        // Update charts
        updateTimelineChart(data.active_tracks);
        updateDistributionChart();
    }

    // Send UI configuration to backend
    function sendConfig() {
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        
        // Gather selected classes
        const checkedClasses = [];
        document.querySelectorAll('.class-filter:checked').forEach(cb => {
            checkedClasses.push(parseInt(cb.value));
        });
        
        const config = {
            action: 'update_config',
            model_name: modelSelect.value,
            tracker_type: trackerSelect.value,
            conf_threshold: parseFloat(confThreshold.value),
            iou_threshold: parseFloat(iouThreshold.value),
            filter_classes: checkedClasses.length === document.querySelectorAll('.class-filter').length ? null : checkedClasses
        };
        
        ws.send(JSON.stringify(config));
    }

    // Add entries to activity log
    function addLogEntry(message, type = 'system') {
        const now = new Date();
        const timeStr = now.toTimeString().split(' ')[0];
        
        const entry = document.createElement('div');
        entry.className = `log-entry ${type}-entry`;
        entry.innerHTML = `
            <span class="log-time">${timeStr}</span>
            <span class="log-msg">${message}</span>
        `;
        
        logContainer.appendChild(entry);
        logContainer.scrollTop = logContainer.scrollHeight;
        
        // Cap logs at 100 entries to avoid memory leak
        while (logContainer.children.length > 100) {
            logContainer.removeChild(logContainer.firstChild);
        }
    }

    // Initialize Chart.js Instances
    function initCharts() {
        // Timeline Line Chart
        const ctxTimeline = document.getElementById('timelineChart').getContext('2d');
        timelineChart = new Chart(ctxTimeline, {
            type: 'line',
            data: {
                labels: timelineLabels,
                datasets: [{
                    label: 'Active Targets',
                    data: timelineData,
                    borderColor: '#4f46e5',
                    backgroundColor: 'rgba(79, 70, 229, 0.05)',
                    borderWidth: 2,
                    tension: 0.3,
                    fill: true,
                    pointRadius: 2,
                    pointBackgroundColor: '#4f46e5'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: { font: { family: 'Outfit', size: 9 } }
                    },
                    y: {
                        beginAtZero: true,
                        grid: { color: '#f3f4f6' },
                        ticks: { stepSize: 1, font: { family: 'Outfit', size: 10 } }
                    }
                }
            }
        });

        // Distribution Horizontal Bar Chart
        const ctxDist = document.getElementById('distributionChart').getContext('2d');
        distributionChart = new Chart(ctxDist, {
            type: 'bar',
            data: {
                labels: [],
                datasets: [{
                    label: 'Cumulative Targets Tracked',
                    data: [],
                    backgroundColor: [
                        'rgba(197, 209, 79, 0.8)',
                        'rgba(219, 157, 179, 0.8)',
                        'rgba(249, 202, 144, 0.8)',
                        'rgba(167, 214, 165, 0.8)',
                        'rgba(130, 224, 255, 0.8)',
                        'rgba(145, 171, 255, 0.8)',
                        'rgba(177, 143, 244, 0.8)'
                    ],
                    borderRadius: 6,
                    borderWidth: 0,
                    barThickness: 18
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    x: {
                        beginAtZero: true,
                        grid: { color: '#f3f4f6' },
                        ticks: { stepSize: 1, font: { family: 'Outfit', size: 10 } }
                    },
                    y: {
                        grid: { display: false },
                        ticks: { font: { family: 'Outfit', size: 11, weight: 'bold' } }
                    }
                }
            }
        });
    }

    // Update the timeline tracking chart
    function updateTimelineChart(activeCount) {
        const timeNow = new Date().toTimeString().split(' ')[0].substring(3); // mm:ss
        
        timelineLabels.push(timeNow);
        timelineData.push(activeCount);
        
        if (timelineLabels.length > maxTimelinePoints) {
            timelineLabels.shift();
            timelineData.shift();
        }
        
        timelineChart.update('none'); // Update without animation for performance
    }

    // Update distribution chart based on aggregated seen tracks
    function updateDistributionChart() {
        const counts = {};
        
        // Count frequencies of classes in seenTracks
        seenTracks.forEach((className) => {
            counts[className] = (counts[className] || 0) + 1;
        });
        
        const sortedClasses = Object.keys(counts).sort((a,b) => counts[b] - counts[a]);
        const dataValues = sortedClasses.map(cls => counts[cls]);
        
        // Map class names to uppercase first letter
        const formattedLabels = sortedClasses.map(cls => cls.charAt(0).toUpperCase() + cls.slice(1));
        
        distributionChart.data.labels = formattedLabels;
        distributionChart.data.datasets[0].data = dataValues;
        distributionChart.update();
    }

    // Reset session trackers (for source/model changes)
    function resetSession() {
        seenTracks.clear();
        metricTotalDetections.innerText = '0';
        metricActiveTracks.innerText = '0';
        timelineLabels.length = 0;
        timelineData.length = 0;
        
        timelineChart.data.labels = [];
        timelineChart.data.datasets[0].data = [];
        timelineChart.update();
        
        distributionChart.data.labels = [];
        distributionChart.data.datasets[0].data = [];
        distributionChart.update();
        
        addLogEntry('Session counters and history reset.', 'system');
    }

    // Event Listeners for Config Inputs
    modelSelect.addEventListener('change', () => {
        resetSession();
        sendConfig();
        addLogEntry(`Switched model to ${modelSelect.value}`, 'system');
    });

    trackerSelect.addEventListener('change', () => {
        resetSession();
        sendConfig();
        addLogEntry(`Switched tracker to ${trackerSelect.options[trackerSelect.selectedIndex].text}`, 'system');
    });

    confThreshold.addEventListener('input', () => {
        confVal.innerText = confThreshold.value;
    });
    
    confThreshold.addEventListener('change', () => {
        sendConfig();
        addLogEntry(`Updated confidence threshold to ${confThreshold.value}`, 'system');
    });

    iouThreshold.addEventListener('input', () => {
        iouVal.innerText = iouThreshold.value;
    });

    iouThreshold.addEventListener('change', () => {
        sendConfig();
        addLogEntry(`Updated IoU threshold to ${iouThreshold.value}`, 'system');
    });

    // Class Filters checkboxes
    selectAllClasses.addEventListener('change', () => {
        const isChecked = selectAllClasses.checked;
        document.querySelectorAll('.class-filter').forEach(cb => {
            cb.checked = isChecked;
        });
        sendConfig();
        addLogEntry(isChecked ? 'All object classes enabled.' : 'Custom object class filtering applied.', 'system');
    });

    classFilters.addEventListener('change', (e) => {
        if (e.target.classList.contains('class-filter')) {
            // Adjust Select All checkbox state
            const allChecked = document.querySelectorAll('.class-filter:checked').length === document.querySelectorAll('.class-filter').length;
            selectAllClasses.checked = allChecked;
            sendConfig();
            addLogEntry(`Class filter updated.`, 'system');
        }
    });

    // Source Selection Handler
    sourceSelect.addEventListener('change', () => {
        const selected = sourceSelect.value;
        resetSession();
        
        if (selected === 'upload') {
            uploadContainer.classList.remove('hidden');
        } else {
            uploadContainer.classList.add('hidden');
            // Change source endpoint
            changeSource(selected);
        }
    });

    // Handle File Selection
    videoUpload.addEventListener('change', () => {
        if (videoUpload.files.length > 0) {
            fileName.innerText = videoUpload.files[0].name;
            fileName.classList.add('text-primary');
        } else {
            fileName.innerText = 'No file chosen';
            fileName.classList.remove('text-primary');
        }
    });

    // Upload Video action
    uploadBtn.addEventListener('click', async () => {
        if (videoUpload.files.length === 0) {
            alert('Please choose a video file first.');
            return;
        }

        const file = videoUpload.files[0];
        const formData = new FormData();
        formData.append('file', file);

        uploadBtn.disabled = true;
        uploadBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Uploading...';
        addLogEntry(`Uploading video file: ${file.name}...`, 'system');

        try {
            const response = await fetch('/upload_video', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();
            if (response.ok) {
                addLogEntry('Upload successful. Starting playback...', 'system');
                resetSession();
                
                // Force stream refresh
                refreshStream();
            } else {
                alert(`Upload failed: ${data.message}`);
                addLogEntry(`Upload failed: ${data.message}`, 'system');
            }
        } catch (error) {
            console.error('Error uploading file:', error);
            alert('An error occurred during file upload.');
        } finally {
            uploadBtn.disabled = false;
            uploadBtn.innerHTML = '<i class="fa-solid fa-upload"></i> Upload & Play';
        }
    });

    // API Call to notify backend of source change
    async function changeSource(sourceType) {
        addLogEntry(`Switching video source to ${sourceType}...`, 'system');
        try {
            const response = await fetch(`/change_source?source_type=${sourceType}`, {
                method: 'POST'
            });
            const data = await response.json();
            if (response.ok) {
                addLogEntry(`Source changed successfully.`, 'system');
                refreshStream();
            } else {
                addLogEntry(`Failed to change source: ${data.message}`, 'system');
            }
        } catch (error) {
            console.error('Error changing source:', error);
        }
    }

    // Refresh video feed img src tag
    function refreshStream() {
        // Append a cache-buster timestamp to force video source reload
        videoFeed.src = `/video_feed?t=${new Date().getTime()}`;
        if (isStreamPaused) {
            resumeStream();
        }
    }

    // Stream playback controls
    function pauseStream() {
        isStreamPaused = true;
        videoFeed.classList.add('hidden');
        videoPlaceholder.classList.remove('hidden');
        toggleStreamBtn.innerHTML = '<i class="fa-solid fa-play"></i> Resume Stream';
        toggleStreamBtn.classList.remove('btn-primary');
        toggleStreamBtn.classList.add('btn-secondary');
        addLogEntry('Stream feed paused.', 'system');
        
        // Notify backend to save resources
        fetch('/pause_stream', { method: 'POST' }).catch(err => console.error(err));
    }

    function resumeStream() {
        isStreamPaused = false;
        videoPlaceholder.classList.add('hidden');
        videoFeed.classList.remove('hidden');
        toggleStreamBtn.innerHTML = '<i class="fa-solid fa-pause"></i> Pause Stream';
        toggleStreamBtn.classList.add('btn-primary');
        toggleStreamBtn.classList.remove('btn-secondary');
        addLogEntry('Stream feed resumed.', 'system');
        
        // Notify backend to resume
        fetch('/resume_stream', { method: 'POST' }).catch(err => console.error(err));
    }

    toggleStreamBtn.addEventListener('click', () => {
        if (isStreamPaused) {
            resumeStream();
        } else {
            pauseStream();
        }
    });

    clearLogsBtn.addEventListener('click', () => {
        logContainer.innerHTML = '';
        addLogEntry('Logs cleared.', 'system');
    });

    // Start Initialization
    initCharts();
    connectWebSocket();
});
