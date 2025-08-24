document.addEventListener('DOMContentLoaded', function() {
    const uploadBox = document.getElementById('uploadBox');
    const fileInput = document.getElementById('fileInput');
    const browseBtn = document.getElementById('browseBtn');
    const resumeText = document.getElementById('resumeText');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const loading = document.getElementById('loading');
    const results = document.getElementById('results');
    const skillsList = document.getElementById('skillsList');
    const jobMatches = document.getElementById('jobMatches');
    const errorDiv = document.getElementById('error');
    const errorMessage = document.getElementById('errorMessage');

   
    uploadBox.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadBox.classList.add('drag-over');
    });

    uploadBox.addEventListener('dragleave', () => {
        uploadBox.classList.remove('drag-over');
    });

    uploadBox.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadBox.classList.remove('drag-over');
        
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            updateFileNameDisplay();
        }
    });

    browseBtn.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', updateFileNameDisplay);

    function updateFileNameDisplay() {
        if (fileInput.files.length > 0) {
            const fileName = fileInput.files[0].name;
            uploadBox.innerHTML = `
                <i class="fas fa-file-alt"></i>
                <h3>${fileName}</h3>
                <p>Click to change file</p>
            `;
        }
    }

    analyzeBtn.addEventListener('click', async () => {
        results.classList.add('hidden');
        errorDiv.classList.add('hidden');
        
        if (fileInput.files.length === 0 && resumeText.value.trim() === '') {
            showError('Please upload a resume file or paste your resume text');
            return;
        }
        
        loading.classList.remove('hidden');
        analyzeBtn.disabled = true;
        
        try {
            const formData = new FormData();
            
            if (fileInput.files.length > 0) {
                formData.append('resume', fileInput.files[0]);
            } else {
                formData.append('resume_text', resumeText.value.trim());
            }
            
            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (response.ok) {
                displayResults(data);
            } else {
                showError(data.error || 'An error occurred during analysis');
            }
        } catch (err) {
            showError('Failed to connect to the server. Please try again later.');
            console.error('Error:', err);
        } finally {
            loading.classList.add('hidden');
            analyzeBtn.disabled = false;
        }
    });
    
    function showError(message) {
        errorMessage.textContent = message;
        errorDiv.classList.remove('hidden');
    }
    
    function displayResults(data) {
        skillsList.innerHTML = '';
        if (data.skills && data.skills.length > 0) {
            data.skills.forEach(skill => {
                const skillElement = document.createElement('span');
                skillElement.className = 'skill-tag';
                skillElement.textContent = skill;
                skillsList.appendChild(skillElement);
            });
        } else {
            skillsList.innerHTML = '<p>No specific skills detected.</p>';
        }
        
        jobMatches.innerHTML = '';
        if (data.matches && data.matches.length > 0) {
            data.matches.forEach(job => {
                const jobElement = document.createElement('div');
                jobElement.className = 'job-card';
                
                const matchPercentage = Math.round(job.match_score * 100);
                
                jobElement.innerHTML = `
                    <div class="job-header">
                        <h3>${job.title || 'No title'}</h3>
                        <span class="match-score">${matchPercentage}% Match</span>
                    </div>
                    ${job.company ? `<p class="job-company">${job.company}</p>` : ''}
                    <p class="job-description">${job.description || 'No description available'}</p>
                    ${job.required_skills && job.required_skills.length > 0 ? `
                        <div class="job-skills">
                            ${job.required_skills.map(skill => `<span class="job-skill">${skill.trim()}</span>`).join('')}
                        </div>
                    ` : ''}
                `;
                
                jobMatches.appendChild(jobElement);
            });
        } else {
            jobMatches.innerHTML = '<p>No matching jobs found.</p>';
        }
        
        results.classList.remove('hidden');
    }
});