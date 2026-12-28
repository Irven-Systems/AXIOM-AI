(() => {
  const size = document.querySelector("#plan-size");
  const method = document.querySelector("#plan-method");
  const command = document.querySelector("#plan-command");
  const status = document.querySelector("#plan-status");
  if (!size || !method || !command) return;

  const updateCommand = () => {
    command.textContent = "kriya train plan " + size.value + " --method " + method.value;
    if (status) status.textContent = "Command updated. Run it locally to generate a plan; this control does not start training.";
  };
  size.addEventListener("change", updateCommand);
  method.addEventListener("change", updateCommand);
})();
