document.getElementById('imageInput').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const results = document.getElementById('results');
    const loader = document.getElementById('loader');

    // Show loader, hide results
    results.classList.add('hidden');
    loader.classList.remove('hidden');

    const formData = new FormData();
    formData.append('image', file);

    try {
        const response = await fetch('http://localhost:5000/predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error('Prediction failed');
        }

        const data = await response.json();

        // Function to update model card
        const updateModel = (modelId, modelData) => {
            document.getElementById(`${modelId}-img`).src = `data:image/jpeg;base64,${modelData.image}`;
            document.getElementById(`${modelId}-time`).textContent = modelData.inference_time;
            document.getElementById(`${modelId}-count`).textContent = modelData.detection_count;
        };

        // Update all 4 models
        updateModel('model1', data.model1);
        updateModel('model2', data.model2);
        updateModel('model3', data.model3);
        updateModel('model4', data.model4);

        // Show results, hide loader
        loader.classList.add('hidden');
        results.classList.remove('hidden');

    } catch (error) {
        console.error('Error:', error);
        alert('An error occurred during prediction.');
        loader.classList.add('hidden');
    }
});
