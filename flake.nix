{
  description = "Flake for github:mahyarmirrashed/alpha-zero";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = nixpkgs.legacyPackages.${system};

        pythonEnv = pkgs.python312.withPackages (
          ps: with ps; [
            mlflow
            numpy
            pytest
            torch
            typer
          ]
        );
      in
      {
        devShells.default = pkgs.mkShell {
          packages = with pkgs; [
            basedpyright
            kubectl
            lefthook
            prettier
            pythonEnv
            ruff
          ];
          shellHook = ''
            export PYTHONDONTWRITEBYTECODE=1
            export KUBECONFIG="$PWD/.kube/config"
          '';
        };
      }
    );
}
