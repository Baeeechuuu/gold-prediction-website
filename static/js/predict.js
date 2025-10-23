// Prediction Page JavaScript
document.addEventListener('DOMContentLoaded', function() {
    const predictForm = document.getElementById('predictForm');
    const trainBtn = document.getElementById('trainBtn');
    const fillSampleBtn = document.getElementById('fillSampleBtn');
    const loading = document.getElementById('loading');
    const resultContainer = document.getElementById('resultContainer');
    
    // Train model button
    if (trainBtn) {
        trainBtn.addEventListener('click', async function() {
            this.disabled = true;
            this.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Melatih Model...';
            
            try {
                const response = await fetch('/api/train', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    }
                });
                
                const result = await response.json();
                
                if (result.success) {
                    showNotification('Model berhasil dilatih! R² Score: ' + result.metrics.r2_score.toFixed(4), 'success');
                    this.innerHTML = '<i class="fas fa-check"></i> Model Sudah Dilatih';
                } else {
                    showNotification('Error: ' + (result.error || 'Gagal melatih model'), 'error');
                    this.disabled = false;
                    this.innerHTML = '<i class="fas fa-graduation-cap"></i> Latih Model';
                }
            } catch (error) {
                showNotification('Error: ' + error.message, 'error');
                this.disabled = false;
                this.innerHTML = '<i class="fas fa-graduation-cap"></i> Latih Model';
            }
        });
    }
    
    // Fill sample data button
    if (fillSampleBtn) {
        fillSampleBtn.addEventListener('click', function() {
            // Sample data from the dataset
            document.getElementById('spx').value = '1447.16';
            document.getElementById('uso').value = '78.47';
            document.getElementById('slv').value = '15.18';
            document.getElementById('eurusd').value = '1.4717';
            
            showNotification('Data contoh telah diisi', 'success');
        });
    }
    
    // Form submission
    if (predictForm) {
        predictForm.addEventListener('submit', async function(e) {
            e.preventDefault();
            
            // Hide result and show loading
            resultContainer.style.display = 'none';
            loading.style.display = 'block';
            
            // Get form data
            const formData = {
                spx: document.getElementById('spx').value,
                uso: document.getElementById('uso').value,
                slv: document.getElementById('slv').value,
                eurusd: document.getElementById('eurusd').value
            };
            
            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify(formData)
                });
                
                const result = await response.json();
                
                // Hide loading
                loading.style.display = 'none';
                
                if (result.success) {
                    // Show result
                    document.getElementById('predictionValue').textContent = result.prediction.toFixed(2);
                    resultContainer.style.display = 'block';
                    
                    // Scroll to result
                    resultContainer.scrollIntoView({ behavior: 'smooth', block: 'center' });
                    
                    showNotification('Prediksi berhasil!', 'success');
                } else {
                    showNotification('Error: ' + (result.error || 'Gagal melakukan prediksi'), 'error');
                }
            } catch (error) {
                loading.style.display = 'none';
                showNotification('Error: ' + error.message, 'error');
            }
        });
    }
});

