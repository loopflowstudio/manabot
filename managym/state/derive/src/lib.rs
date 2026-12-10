//! Derives for card-definition AST types: `Walk` (exhaustive child traversal),
//! `Authoring` (strict JSON) and `CatalogBin` (the binary catalog).
//!
//! `Walk` type, field and variant names follow serde (`rename`, `flatten`, `skip`)
//! so the names a walk reports match the names `Serialize` emits.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as Tokens;
use quote::{format_ident, quote};
use syn::{
    parse_macro_input, spanned::Spanned, Attribute, Data, DeriveInput, Expr, Fields, GenericParam,
    Lit, Token,
};

mod authoring;
mod catalog_bin;

#[derive(Default)]
struct AuthorAttrs {
    tag: Option<String>,
    rename: Option<String>,
    default_type: bool,
    default: Option<Expr>,
    flatten: bool,
    runtime: bool,
    integer: bool,
    bare: bool,
}

fn author_attrs(list: &[Attribute]) -> syn::Result<AuthorAttrs> {
    let mut out = AuthorAttrs::default();
    for attr in list.iter().filter(|attr| attr.path().is_ident("author")) {
        attr.parse_nested_meta(|meta| {
            let text = |meta: &syn::meta::ParseNestedMeta| -> syn::Result<String> {
                Ok(meta.value()?.parse::<syn::LitStr>()?.value())
            };
            if meta.path.is_ident("tag") {
                out.tag = Some(text(&meta)?);
            } else if meta.path.is_ident("rename") {
                out.rename = Some(text(&meta)?);
            } else if meta.path.is_ident("default") {
                if meta.input.peek(Token![=]) {
                    out.default = Some(meta.value()?.parse()?);
                } else {
                    out.default_type = true;
                }
            } else if meta.path.is_ident("flatten") {
                out.flatten = true;
            } else if meta.path.is_ident("runtime") {
                out.runtime = true;
            } else if meta.path.is_ident("integer") {
                out.integer = true;
            } else if meta.path.is_ident("bare") {
                out.bare = true;
            } else {
                return Err(meta.error("unknown author attribute"));
            }
            Ok(())
        })?;
    }
    Ok(out)
}

#[proc_macro_derive(Authoring, attributes(author))]
pub fn derive_authoring(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    authoring::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

#[proc_macro_derive(CatalogBin, attributes(author))]
pub fn derive_catalog_bin(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    catalog_bin::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

#[derive(Default)]
struct Attrs {
    rename: Option<String>,
    skip: bool,
    flatten: bool,
    rename_all: Option<String>,
}

fn snake_case(name: &str) -> String {
    let mut out = String::new();
    for (index, ch) in name.chars().enumerate() {
        if ch.is_uppercase() {
            if index > 0 {
                out.push('_');
            }
            out.extend(ch.to_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

fn attrs(list: &[Attribute]) -> syn::Result<Attrs> {
    let mut out = Attrs::default();
    for attr in list {
        let walk = attr.path().is_ident("walk");
        if !walk && !attr.path().is_ident("serde") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("skip") {
                out.skip = true;
            } else if meta.path.is_ident("skip_serializing") && !walk {
                out.skip = true;
            } else if meta.path.is_ident("flatten") {
                out.flatten = true;
            } else if meta.path.is_ident("rename_all") {
                let expr: Expr = meta.value()?.parse()?;
                if let Expr::Lit(lit) = &expr {
                    if let Lit::Str(rule) = &lit.lit {
                        out.rename_all = Some(rule.value());
                    }
                }
            } else if meta.path.is_ident("rename") {
                let expr: Expr = meta.value()?.parse()?;
                if let Expr::Lit(lit) = &expr {
                    if let Lit::Str(name) = &lit.lit {
                        out.rename = Some(name.value());
                    }
                }
            } else if meta.input.peek(Token![=]) {
                let _: Expr = meta.value()?.parse()?;
            } else if meta.input.peek(syn::token::Paren) {
                let content;
                syn::parenthesized!(content in meta.input);
                let _: Tokens = content.parse()?;
            }
            Ok(())
        })?;
    }
    Ok(out)
}

/// Statements visiting every field of one variant or struct body.
fn fields(owner: &str, fields: &Fields, access: &[Tokens]) -> syn::Result<Tokens> {
    let mut out = Tokens::new();
    for (index, field) in fields.iter().enumerate() {
        let attrs = attrs(&field.attrs)?;
        if attrs.skip {
            continue;
        }
        let value = &access[index];
        if attrs.flatten {
            out.extend(quote! { ::managym_state::walk::Walk::walk(#value, v); });
            continue;
        }
        let name = attrs.rename.unwrap_or_else(|| match &field.ident {
            Some(ident) => ident.to_string(),
            None => index.to_string(),
        });
        out.extend(quote! {
            v.field(#owner, #name, #value);
            ::managym_state::walk::Walk::walk(#value, v);
        });
    }
    Ok(out)
}

#[proc_macro_derive(Walk, attributes(walk))]
pub fn derive_walk(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

fn expand(input: &DeriveInput) -> syn::Result<Tokens> {
    let name = &input.ident;
    let owner = attrs(&input.attrs)?
        .rename
        .unwrap_or_else(|| name.to_string());
    let mut generics = input.generics.clone();
    for param in &mut generics.params {
        if let GenericParam::Type(ty) = param {
            ty.bounds
                .push(syn::parse_quote!(::managym_state::walk::Walk));
            ty.bounds.push(syn::parse_quote!('static));
        }
    }
    let (impl_generics, _, _) = generics.split_for_impl();
    let (_, ty_generics, where_clause) = input.generics.split_for_impl();

    let body = match &input.data {
        Data::Struct(data) => {
            let names: Vec<_> = data
                .fields
                .iter()
                .enumerate()
                .map(|(i, f)| match &f.ident {
                    Some(ident) => quote!(&self.#ident),
                    None => {
                        let index = syn::Index::from(i);
                        quote!(&self.#index)
                    }
                })
                .collect();
            fields(&owner, &data.fields, &names)?
        }
        Data::Enum(data) => {
            let mut arms = Vec::new();
            let rule = attrs(&input.attrs)?.rename_all;
            if let Some(rule) = rule.as_deref().filter(|rule| *rule != "snake_case") {
                return Err(syn::Error::new(
                    input.span(),
                    format!("unsupported rename_all {rule}"),
                ));
            }
            for variant in &data.variants {
                let vattrs = attrs(&variant.attrs)?;
                let ident = &variant.ident;
                let vname = vattrs.rename.unwrap_or_else(|| {
                    if rule.is_some() {
                        snake_case(&ident.to_string())
                    } else {
                        ident.to_string()
                    }
                });
                let binds: Vec<_> = (0..variant.fields.len())
                    .map(|i| format_ident!("f{}", i))
                    .collect();
                let access: Vec<_> = binds.iter().map(|b| quote!(#b)).collect();
                let visit = fields(&format!("{owner}::{vname}"), &variant.fields, &access)?;
                let pattern = match &variant.fields {
                    Fields::Unit => quote!(Self::#ident),
                    Fields::Unnamed(_) => quote!(Self::#ident(#(#binds),*)),
                    Fields::Named(named) => {
                        let idents = named.named.iter().map(|f| f.ident.as_ref().unwrap());
                        quote!(Self::#ident { #(#idents: #binds),* })
                    }
                };
                arms.push(quote! {
                    #pattern => {
                        v.variant(#owner, #vname);
                        #visit
                    }
                });
            }
            quote! { match self { #(#arms)* } }
        }
        Data::Union(_) => {
            return Err(syn::Error::new(
                input.span(),
                "Walk does not support unions",
            ))
        }
    };

    Ok(quote! {
        impl #impl_generics ::managym_state::walk::Walk for #name #ty_generics #where_clause {
            fn walk(&self, v: &mut dyn ::managym_state::walk::Visitor) {
                v.node(self);
                #body
            }
        }
    })
}
