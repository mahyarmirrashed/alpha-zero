{
  description = "Flake for github:mahyarmirrashed/alpha-zero";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
    nixpkgs-basedpyright.url = "github:NixOS/nixpkgs/a0374025a863d007d98e3297f6aa46cc3141c2f0";
    nixpkgs-cuda.url = "github:flox/nixpkgs/stable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    {
      self,
      nixpkgs,
      nixpkgs-basedpyright,
      nixpkgs-cuda,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        basedpyright = nixpkgs-basedpyright.legacyPackages.${system}.basedpyright;

        pythonPackages =
          ps: with ps; [
            numpy
            pytest
            torch
            typer
          ];
        # The solver scores checkpoints on the CPU, so only the default shell has it.
        pythonEnv = pkgs.python312.withPackages (
          ps: pythonPackages ps ++ [ (ps.callPackage ./packages/bitbully.nix { }) ]
        );

        # Flox caches CUDA builds only for its own nixpkgs branches, at cache.flox.dev.
        cudaPkgs = import nixpkgs-cuda {
          inherit system;
          config = {
            allowUnfree = true;
            cudaSupport = true;
          };
        };
        pythonEnvCuda = cudaPkgs.python3.buildEnv.override {
          extraLibs = pythonPackages cudaPkgs.python3.pkgs;
          ignoreCollisions = true;
        };

        mkDevShell =
          pythonEnv:
          pkgs.mkShell {
            packages = [
              pkgs.lefthook
              pkgs.prettier
              pkgs.ruff
              basedpyright
              pythonEnv
            ];
            shellHook = ''
              export PYTHONDONTWRITEBYTECODE=1
            '';
          };
      in
      {
        devShells = {
          default = mkDevShell pythonEnv;
        }
        // pkgs.lib.optionalAttrs (system == "x86_64-linux") {
          cuda = mkDevShell pythonEnvCuda;
        };
      }
    );
}
