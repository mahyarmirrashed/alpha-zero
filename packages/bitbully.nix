{
  lib,
  buildPythonPackage,
  fetchPypi,

  # build-system
  cmake,
  ninja,
  pybind11,
  setuptools,
  wheel,
}:

buildPythonPackage rec {
  pname = "bitbully";
  version = "0.1.1";
  pyproject = true;

  src = fetchPypi {
    inherit pname version;
    hash = "sha256-auuDoWfnCNRZnGkbxuMpFMLRwxNFeIWt5GYhh8nVnmE=";
  };

  build-system = [
    cmake
    ninja
    pybind11
    setuptools
    wheel
  ];

  # The CMake build is driven by setuptools, so nixpkgs must not run its own
  # configure phase.
  dontUseCmakeConfigure = true;

  # The opening book package, bitbully-databases, is not packaged. The solver
  # works without it, but `bitbully.BitBully()` loads a book by default, so use
  # `bitbully.bitbully_core.BitBullyCore` instead.
  dontCheckRuntimeDeps = true;

  pythonImportsCheck = [ "bitbully.bitbully_core" ];

  meta = {
    description = "Fast perfect-play Connect Four solver with Python bindings";
    homepage = "https://github.com/MarkusThill/BitBully";
    license = lib.licenses.agpl3Plus;
    maintainers = with lib.maintainers; [ mahyarmirrashed ];
  };
}
