# Release process

The release process uses
[cargo-release](https://github.com/crate-ci/cargo-release) to simplify releasing
multiple crates from a single repository.

1. Update `CHANGELOG.md` in root of repo.
2. Run `cargo release changes` to find out which crates changed since the
   previous release
3. Run `cargo release --workspace <new_version>` to do a dry run. Alternatively
   use `cargo release -p crate1 -p crate2 <new_version>` to do this just for
   crates with changes in the new release. You can also use the `--exclude` flag
   to exclude packages that haven't changed.
4. If the dry run looks good, run step 2 again with the `--execute` flag

## Publishing the npm package

1. Update `version` in `js/package.json`
2. Run `just wasm` to build the package contents
3. In the `js` directory, run `npm publish --dry-run --access public` and check
   that the listed files include `dist/ocrs.js`, `dist/ocrs.d.ts` and
   `dist/ocrs_bg.wasm`
4. Run `npm publish --access public`
