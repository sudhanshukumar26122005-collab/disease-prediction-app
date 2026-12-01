/**
 * MediPredict AI - Client-side Interactive Logic
 * Summer Training Project
 */

document.addEventListener("DOMContentLoaded", function () {
  // Initialize Bootstrap Tooltips if available
  const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
  tooltipTriggerList.map(function (tooltipTriggerEl) {
    return new bootstrap.Tooltip(tooltipTriggerEl);
  });

  const symptomSearchInput = document.getElementById("symptomSearch");
  const symptomsContainer = document.getElementById("symptomsListContainer");
  const selectedBadgesContainer = document.getElementById("selectedBadgesContainer");
  const symptomCounter = document.getElementById("symptomCountBadge");
  const hiddenSelect = document.getElementById("symptomsHiddenSelect");
  const predictForm = document.getElementById("predictForm");
  const submitBtn = document.getElementById("submitPredictBtn");

  // Keep track of selected symptom IDs
  let selectedSymptoms = new Set();

  // Initialize from hidden select options (e.g., if re-rendered after flash validation)
  if (hiddenSelect) {
    Array.from(hiddenSelect.options).forEach(opt => {
      if (opt.selected) {
        selectedSymptoms.add(opt.value);
      }
    });
    updateUI();
  }

  // Symptom Search Filter
  if (symptomSearchInput && symptomsContainer) {
    symptomSearchInput.addEventListener("input", function (e) {
      const query = e.target.value.toLowerCase().trim();
      const tags = symptomsContainer.querySelectorAll(".symptom-tag-selectable");
      let matches = 0;

      tags.forEach(tag => {
        const text = tag.getAttribute("data-label").toLowerCase();
        if (text.includes(query)) {
          tag.style.display = "inline-block";
          matches++;
        } else {
          tag.style.display = "none";
        }
      });

      const noMatchEl = document.getElementById("noSymptomMatch");
      if (noMatchEl) {
        noMatchEl.style.display = matches === 0 ? "block" : "none";
      }
    });
  }

  // Handle clicking symptom tag pills
  document.addEventListener("click", function (e) {
    const tag = e.target.closest(".symptom-tag-selectable");
    if (tag) {
      const symId = tag.getAttribute("data-id");
      if (selectedSymptoms.has(symId)) {
        selectedSymptoms.delete(symId);
      } else {
        selectedSymptoms.add(symId);
      }
      updateUI();
    }

    // Handle clicking remove button on selected badges
    const removeBtn = e.target.closest(".remove-symptom-btn");
    if (removeBtn) {
      const symId = removeBtn.getAttribute("data-id");
      selectedSymptoms.delete(symId);
      updateUI();
    }

    // Quick add pills from popular list
    const quickTag = e.target.closest(".quick-add-tag");
    if (quickTag) {
      const symId = quickTag.getAttribute("data-id");
      if (selectedSymptoms.has(symId)) {
        selectedSymptoms.delete(symId);
      } else {
        selectedSymptoms.add(symId);
      }
      updateUI();
    }
  });

  // Update UI Elements and Hidden Form Field
  function updateUI() {
    // 1. Update hidden select options
    if (hiddenSelect) {
      Array.from(hiddenSelect.options).forEach(opt => {
        opt.selected = selectedSymptoms.has(opt.value);
      });
    }

    // 2. Update visual active state on tag elements
    document.querySelectorAll(".symptom-tag-selectable, .quick-add-tag").forEach(tag => {
      const symId = tag.getAttribute("data-id");
      if (selectedSymptoms.has(symId)) {
        tag.classList.add("selected");
      } else {
        tag.classList.remove("selected");
      }
    });

    // 3. Render selected badges
    if (selectedBadgesContainer) {
      selectedBadgesContainer.innerHTML = "";
      if (selectedSymptoms.size === 0) {
        selectedBadgesContainer.innerHTML = '<span class="text-muted small italic">No symptoms selected yet. Click from the catalog below or use the search bar.</span>';
      } else {
        selectedSymptoms.forEach(symId => {
          const tagEl = document.querySelector(`.symptom-tag-selectable[data-id="${symId}"]`);
          const label = tagEl ? tagEl.getAttribute("data-label") : symId.replace(/_/g, " ");

          const badge = document.createElement("span");
          badge.className = "selected-badge";
          badge.innerHTML = `
            <span>${label}</span>
            <button type="button" class="btn-close-custom remove-symptom-btn" data-id="${symId}" title="Remove">&times;</button>
          `;
          selectedBadgesContainer.appendChild(badge);
        });
      }
    }

    // 4. Update counter badge and submit button validation
    if (symptomCounter) {
      const count = selectedSymptoms.size;
      if (count === 0) {
        symptomCounter.className = "badge bg-secondary";
        symptomCounter.innerText = "0 Selected (Min: 3)";
      } else if (count < 3) {
        symptomCounter.className = "badge bg-warning text-dark";
        symptomCounter.innerText = `${count} Selected (Add ${3 - count} more)`;
      } else {
        symptomCounter.className = "badge bg-success";
        symptomCounter.innerText = `${count} Selected ✓ Ready`;
      }
    }

    // 5. Button state
    if (submitBtn) {
      if (selectedSymptoms.size >= 3) {
        submitBtn.removeAttribute("disabled");
      } else {
        // Keep enabled so form validation can trigger friendly warning if clicked prematurely
        submitBtn.removeAttribute("disabled");
      }
    }
  }

  // Form Submit Interception for validation
  if (predictForm) {
    predictForm.addEventListener("submit", function (e) {
      if (selectedSymptoms.size < 3) {
        e.preventDefault();
        alert("Clinical Requirement: Please select at least 3 symptoms before running the machine learning analysis.");
        if (symptomSearchInput) {
          symptomSearchInput.focus();
        }
        return false;
      }

      // Add loading state to button
      if (submitBtn) {
        submitBtn.innerHTML = `
          <span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>
          Analyzing Symptoms via ML Pipeline...
        `;
        submitBtn.disabled = true;
        // Submit programmatically after disabling
        predictForm.submit();
      }
    });
  }

  // Clear all button
  const clearBtn = document.getElementById("clearSymptomsBtn");
  if (clearBtn) {
    clearBtn.addEventListener("click", function () {
      selectedSymptoms.clear();
      updateUI();
    });
  }
});
